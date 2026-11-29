// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "semantic_type_fixtures.hpp"
#include "api_boundary.hpp"
#include "context_core.hpp"
#include "direct_projection_fixture.hpp"
#include "geometry_literal_contract.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <memory_resource>
#include <string_view>
#include <vector>

namespace {

std::string_view text(cugeo::geometry::cudf::detail::ProgramExecutionSchema const& schema,
                      cugeo::geometry::cudf::detail::ProgramExecutionTextRange range) {
  auto value = schema.text(range);
  return {reinterpret_cast<char const*>(value.data()), value.size()};
}

bool same_digest(cugeo_geometry_cudf_digest256 const& left,
                 cugeo_geometry_cudf_digest256 const& right) noexcept {
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

template <class Fixture>
cugeo_geometry_cudf_program* make_program(Fixture& fixture, cugeo_geometry_cudf_context** output_context) {
  using namespace cugeo::geometry::cudf::detail;
  *output_context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(**output_context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  assert(preflight.build_execution_schema);
  return copy_program(*output_context, fixture.descriptor, preflight,
                      std::pmr::get_default_resource());
}

void expression_schema_is_complete_owned_and_canonical() {
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  cugeo_geometry_cudf_context* context{};
  auto* program = make_program(fixture, &context);
  auto const* schema = program->execution_schema();
  assert(schema != nullptr);
  assert(schema->operations().size() == fixture.operations.size());
  assert(schema->operations()[3].stage_id == 3);
  assert(schema->operations()[3].operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL);
  assert(schema->operations()[3].semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL);
  assert(schema->operations()[3].subject_id == 22);
  assert(schema->operations()[3].input0 == 2);
  assert(schema->operations()[3].domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS);
  assert(same_digest(schema->operations()[3].semantic_digest,
                     fixture.operations[3].semantic_digest));
  assert(schema->parameters().size() == 1);
  assert(schema->parameters()[0].operation_index == 2);
  assert(schema->parameters()[0].occurrence_id == 21);
  assert(schema->parameters()[0].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
  assert(schema->parameters()[0].nullable == 0);
  assert(text(*schema, schema->parameters()[0].name) == "limit");
  auto const& result = schema->result();
  assert(result.operation_index == 4);
  assert(result.shape == CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR);
  assert(result.source_kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE);
  assert(result.source_subject_id == 22);
  assert(result.domain0 == 10);
  assert(result.domain_kind == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS);
  assert(result.row_behavior == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN);
  assert(result.null_conversion == CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE);
  assert(result.scalar_value.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
  assert(result.scalar_value.nullable == 1);
  assert(result.scalar_value.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
  assert(result.scalar_value.decimal_precision == 0);
  assert(result.scalar_value.decimal_scale == 0);
  assert(result.scalar_value.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE);
  assert(result.scalar_value.timestamp_adjusted_to_utc ==
         CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE);
  assert(same_digest(
      result.scalar_value.type_digest,
      cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 1)));
  assert(text(*schema, result.multiplicity) == "contract");
  assert(text(*schema, result.ordering) == "seal");
  assert(same_digest(schema->result_contract_digest(),
                     fixture.descriptor.result_contract_digest));
  assert(same_digest(schema->physical_program_seal(),
                     fixture.descriptor.physical_program_seal));

  fixture.parameter_name.fill('x');
  fixture.contract.fill('y');
  fixture.seal.fill('z');
  fixture.operations.fill({});
  fixture.semantics.fill({});
  assert(text(*schema, schema->parameters()[0].name) == "limit");
  assert(text(*schema, schema->result().multiplicity) == "contract");
  assert(text(*schema, schema->result().ordering) == "seal");
  assert(schema->operations()[4].operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT);
  program->release();
  context->release();
}

void relation_and_unit_results_are_extracted() {
  {
    cugeo::geometry::cudf::test::DirectProjectionProgramFixture fixture;
    cugeo_geometry_cudf_context* context{};
    auto* program = make_program(fixture, &context);
    auto const& schema = *program->execution_schema();
    assert(schema.operations().size() == 2);
    assert(schema.operations()[0].operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ);
    assert(schema.operations()[1].operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT);
    assert(schema.result().shape == CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert(schema.result().source_subject_id == 10);
    assert(schema.result().row_identity_kind == CUGEO_GEOMETRY_CUDF_ROW_SOURCE);
    assert(schema.result_fields().size() == 1);
    assert(schema.result_fields()[0].field_id == 100);
    program->release();
    context->release();
  }
  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    cugeo_geometry_cudf_context* context{};
    auto* program = make_program(fixture, &context);
    auto const& schema = *program->execution_schema();
    assert(schema.parameters().empty());
    assert(schema.result().shape == CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert(schema.result().source_kind == CUGEO_GEOMETRY_CUDF_REF_RELATION);
    assert(schema.result().source_subject_id == 11);
    assert(schema.result().row_identity_kind == CUGEO_GEOMETRY_CUDF_ROW_GROUP);
    assert(schema.result().row_identity0 == 10);
    assert(schema.result_fields().size() == 2);
    assert(schema.result_fields()[0].field_id == 200);
    assert(schema.result_fields()[1].field_id == 201);
    assert(text(schema, schema.result_fields()[0].name) == "rows");
    assert(text(schema, schema.result_fields()[1].name) == "valid");
    program->release();
    context->release();
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    cugeo_geometry_cudf_context* context{};
    auto* program = make_program(fixture, &context);
    auto const& schema = *program->execution_schema();
    assert(schema.result().shape == CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert(schema.result_fields().empty());
    assert(schema.operations().size() == 2);
    program->release();
    context->release();
  }
}

void fixed_width_literal_payload_is_owned_exactly() {
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  auto& descriptor_literal = fixture.operations[2];
  descriptor_literal.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  descriptor_literal.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  descriptor_literal.semantic_name = {};
  descriptor_literal.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  descriptor_literal.nullable = 0;
  descriptor_literal.value_valid = 1;
  descriptor_literal.value_bits = 0xffff'ffff'8000'0000ull;
  fixture.semantics[11].tag = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  cugeo_geometry_cudf_context* context{};
  auto* program = make_program(fixture, &context);
  auto const operations = program->execution_schema()->operations();
  assert(operations.size() == 5);
  auto const& literal = operations[2];
  assert(literal.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL);
  assert(literal.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL);
  assert(literal.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
  assert(literal.nullable == 0);
  assert(literal.value_valid == 1);
  assert(literal.value_bits == 0xffff'ffff'8000'0000ull);
  fixture.operations[2].value_valid = 0;
  fixture.operations[2].value_bits = 0;
  assert(literal.value_valid == 1);
  assert(literal.value_bits == 0xffff'ffff'8000'0000ull);
  program->release();
  context->release();

  cugeo::geometry::cudf::test::ExpressionProgramFixture null_fixture;
  auto& descriptor_null = null_fixture.operations[2];
  descriptor_null.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  descriptor_null.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  descriptor_null.semantic_name = {};
  descriptor_null.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  descriptor_null.nullable = 1;
  descriptor_null.type_digest =
      cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
  descriptor_null.value_valid = 0;
  descriptor_null.value_bits = 0;
  null_fixture.semantics[11].tag = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  null_fixture.semantics[12].arguments[2] = 1;
  null_fixture.semantics[12].text0 =
      cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
  null_fixture.semantics[16].arguments[2] = 1;
  null_fixture.semantics[16].text0 =
      cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
  auto* null_program = make_program(null_fixture, &context);
  auto const& owned_null = null_program->execution_schema()->operations()[2];
  assert(owned_null.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
  assert(owned_null.nullable == 1);
  assert(owned_null.value_valid == 0);
  assert(owned_null.value_bits == 0);
  null_program->release();
  context->release();
}

void geometry_wkt_literal_contract_is_fail_closed_and_owned() {
  using namespace cugeo::geometry::cudf::detail;
  auto bytes = [](std::string_view value) {
    return cugeo_geometry_cudf_bytes{reinterpret_cast<std::uint8_t const*>(value.data()),
                       value.size()};
  };
  auto assert_parser_parity = [&](std::string_view value, bool accepted) {
    auto contract = parse_geometry_wkt_literal(bytes(value));
    auto materialized = parse_geometry_wkt_literal(
        bytes(value), geometry_literal_detail::materialize_geometry_wkt);
    assert(contract.has_value() == accepted);
    assert(materialized.has_value() == accepted);
    if (!accepted) return;
    assert(contract->family_mask == materialized->family_mask);
    assert(contract->axes == materialized->axes);
    assert(contract->srid == materialized->srid);
    assert(contract->coordinates.empty());
    assert(contract->ring_offsets.empty());
    assert(!materialized->coordinates.empty());
  };
  for (auto value : {
           "POINT (-111.7610 34.8697)",
           " \tpoint\r\n( -1. 2E+1 ) \n",
           "POINT (.5 -0)",
           "POINT (1. 2)",
           "POINT (1e-323 0)",
           "POLYGON((0 0, 2 0, 2 2, 0 0))",
           "POLYGON((0 0, 2 0, 2 2, 0 0),"
           "(0.5 0.5, 1 0.5, 0.5 0.5, 0.5 0.5))",
           " polygon ( ( 0 0 , 1 0 , 0 1 , 0 0 ) ) ",
       }) {
    assert_parser_parity(value, true);
  }
  for (auto value : {
           "",
           "SRID=4326;POINT (1 2)",
           "LINESTRING (0 0, 1 1)",
           "MULTIPOLYGON(((0 0, 1 0, 0 1, 0 0)))",
           "POINT EMPTY",
           "POINT (nan 1)",
           "POINT (inf 1)",
           "POINT (+1 2)",
           "POINT (-. 2)",
           "POINT (1e 2)",
           "POINT (1e+ 2)",
           "POINT (1.e2 0)",
           "POINT (1e-9999 0)",
           "POINT (1,2)",
           "POINT (1 2 3)",
           "POINT (1 2, 3 4)",
           "POINT (1 2) trailing",
           "POLYGON(())",
           "POLYGON((0 0, 1 0, 0 0))",
           "POLYGON((0 0, 1 0, 0 1, 1 1))",
           "POLYGON((0 0, 1 0, 0 1, 0 0),)",
           "POLYGON((0 0, 1 0, 0 1, 0 0)",
       }) {
    assert_parser_parity(value, false);
  }
  auto point = parse_geometry_wkt_literal(bytes("POINT (-111.7610 34.8697)"));
  assert(point.has_value());
  assert(point->family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(point->axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  assert(point->srid == 0);
  assert(point->coordinates.empty());
  auto materialized_point = parse_geometry_wkt_literal(
      bytes("POINT (-111.7610 34.8697)"),
      geometry_literal_detail::materialize_geometry_wkt);
  assert(materialized_point.has_value());
  assert(materialized_point->coordinates ==
         (std::vector<double>{-111.7610, 34.8697, 0.0, 0.0}));
  assert(materialized_point->ring_offsets.empty());
  auto polygon = parse_geometry_wkt_literal(
      bytes("POLYGON((0 0, 2 0, 2 2, 0 0),"
            "(0.5 0.5, 1 0.5, 0.5 0.5, 0.5 0.5))"),
      geometry_literal_detail::materialize_geometry_wkt);
  assert(polygon.has_value());
  assert(polygon->family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
  assert(polygon->coordinates.size() == 32);
  assert(polygon->ring_offsets ==
         (std::vector<std::uint64_t>{0, 4, 8}));
  auto mixed_case = parse_geometry_wkt_literal(
      bytes(" \tpoint\r\n( -1. 2E+1 ) \n"),
      geometry_literal_detail::materialize_geometry_wkt);
  assert(mixed_case.has_value());
  assert(mixed_case->coordinates ==
         (std::vector<double>{-1.0, 20.0, 0.0, 0.0}));
  assert(geometry_wkt_literal_detail_matches(
      bytes(kPointWktLiteralDetail), CUGEO_GEOMETRY_CUDF_FAMILY_POINT));
  assert(!geometry_wkt_literal_detail_matches(
      bytes(kPolygonWktLiteralDetail), CUGEO_GEOMETRY_CUDF_FAMILY_POINT));

  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  std::string wkt = "POINT (-111.7610 34.8697)";
  std::string detail{kPointWktLiteralDetail};
  auto digest = geometry_wkt_literal_type_digest(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(digest.has_value());
  auto const& expected_point_digest = cugeo::geometry::cudf::test::kPointLiteralTypeDigest;
  assert(std::memcmp(digest->bytes, expected_point_digest,
                     sizeof(expected_point_digest)) == 0);
  auto const& expected_xyz_digest = cugeo::geometry::cudf::test::kPointXyzTypeDigest;
  auto const xyz = canonical_geometry_type_digest(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 2u, true, true, 0, false);
  assert(xyz.has_value());
  assert(std::memcmp(xyz->bytes, expected_xyz_digest, sizeof(expected_xyz_digest)) == 0);
  auto canonical_point = canonical_geometry_type_digest(
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 1u, false, false, 0, false);
  assert(canonical_point.has_value());
  assert(std::memcmp(canonical_point->bytes, expected_point_digest,
                     sizeof(expected_point_digest)) == 0);
  cugeo_geometry_cudf_semantic_record argument = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
  argument.kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT;
  argument.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  argument.geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
  argument.geometry_flags = 1u << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT;
  assert(canonical_geometry_record_valid(argument, *canonical_point));
  auto canonical_polygon = canonical_geometry_type_digest(
      CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 1u, false, false, 0, false);
  assert(canonical_polygon.has_value());
  assert(!canonical_geometry_record_valid(argument, *canonical_polygon));
  auto& literal = fixture.operations[2];
  literal.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  literal.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  literal.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  literal.type_digest = *digest;
  literal.nullable = 0;
  literal.value_valid = 1;
  literal.value_bits = 0;
  literal.semantic_name = bytes(wkt);
  literal.semantic_detail = bytes(detail);
  ProgramExecutionSchema schema(std::pmr::get_default_resource(),
                                fixture.descriptor);
  assert(schema.geometry_literals().size() == 1);
  auto const owned = schema.geometry_literals().front();
  assert(owned.operation_index == 2);
  assert(owned.occurrence_id == literal.subject_id);
  assert(owned.family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(owned.axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  assert(owned.srid == 0);
  assert(same_digest(owned.type_digest, *digest));
  wkt.assign(wkt.size(), 'x');
  detail.assign(detail.size(), 'y');
  assert(text(schema, owned.wkt) == "POINT (-111.7610 34.8697)");
  assert(text(schema, schema.operations()[2].semantic_detail) ==
         kPointWktLiteralDetail);
}

void canonical_date_trunc_cache_uses_occurrence_subject_namespace() {
  using namespace cugeo::geometry::cudf::detail;
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  std::string call_name{"core:date_trunc"};
  std::string call_detail{"text_timestamp"};

  // Relation ids 0 and 1 deliberately overlap the timestamp Field occurrence
  // id 0 and unit Literal occurrence id 1. Bare subject-id matching sees both
  // Read/Project and Field/Literal as producers; canonical occurrence lookup
  // must ignore relation-producing operations.
  fixture.operations[0].subject_id = 0;
  fixture.boundaries[0].domain0 = 0;
  fixture.operations[1].subject_id = 0;
  fixture.operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  fixture.operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  fixture.operations[2].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  fixture.operations[2].nullable = 0;
  fixture.operations[2].value_valid = 1;
  fixture.operations[2].subject_id = 1;
  fixture.operations[2].semantic_name = cugeo::geometry::cudf::test::bytes("month", 5);
  fixture.operations[2].type_digest =
      cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 0);

  auto& call = fixture.operations[3];
  call.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
  call.nullable = 1;
  call.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  call.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
  call.type_digest =
      cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1);
  call.semantic_name = cugeo::geometry::cudf::test::bytes(call_name.data(), call_name.size());
  call.semantic_detail =
      cugeo::geometry::cudf::test::bytes(call_detail.data(), call_detail.size());
  call.subject_id = 2;
  fixture.operations[4].subject_id = 2;
  fixture.references[0].id = 1;
  fixture.references[1].id = 0;

  auto set_value = [&](std::size_t index, std::uint32_t kind,
                       std::uint64_t ordinal, std::uint32_t type,
                       std::uint32_t nullable, std::uint32_t layout,
                       std::uint32_t time_unit, std::uint32_t adjusted) {
    auto& record = fixture.semantics[index];
    record.kind = kind;
    record.tag = 2;
    record.arguments[0] = ordinal;
    record.arguments[1] = type;
    record.arguments[2] = nullable;
    record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.arguments[4] = layout;
    record.arguments[5] = 0;
    record.arguments[6] = 0;
    record.arguments[7] =
        (static_cast<std::uint64_t>(adjusted) << 32u) | time_unit;
    record.text0 = cugeo::geometry::cudf::test::fixture_type_digest_text(type, nullable);
  };
  fixture.semantics[14].tag = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
  fixture.semantics[14].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT;
  fixture.semantics[14].arguments[7] = (std::uint64_t{2} << 32u) | 1;
  set_value(15, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 0,
            CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE);
  set_value(16, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1,
            CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
  set_value(17, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1,
            CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
  set_value(20, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1,
            CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
  set_value(21, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1,
            CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);

  std::array<cugeo_geometry_cudf_program_operation, 6> operations{};
  std::copy_n(fixture.operations.begin(), 4, operations.begin());
  operations[4] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
  operations[4].stage_id = 4;
  operations[4].operation_index = 4;
  operations[4].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PROJECT;
  operations[4].subject_id = 1;
  operations[4].semantic_offset = 19;
  operations[4].semantic_count = 1;
  operations[5] = fixture.operations[4];
  operations[5].stage_id = 5;
  operations[5].operation_index = 5;

  std::array<cugeo_geometry_cudf_program_stage, 6> stages{};
  std::copy(fixture.stages.begin(), fixture.stages.end(), stages.begin());
  stages[4].operation_offset = 4;
  stages[5] = stages[4];
  stages[5].stage_id = 5;
  stages[5].operation_offset = 5;

  auto descriptor = fixture.descriptor;
  descriptor.operations = operations.data();
  descriptor.operation_count = operations.size();
  descriptor.stages = stages.data();
  descriptor.stage_count = stages.size();
  ProgramExecutionSchema schema(std::pmr::get_default_resource(), descriptor);
  assert(schema.date_trunc_calls().size() == 1);
  auto const& cached = schema.date_trunc_calls().front();
  assert(cached.operation_index == 3);
  assert(cached.unit_operation_index == 2);
  assert(cached.timestamp_operation_index == 1);
  assert(cached.operation.input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND);
  assert(cached.operation.nullable == 1);
}

void standalone_sort_is_validated_and_ingested_with_exact_lineage() {
  using namespace cugeo::geometry::cudf::detail;
  cugeo::geometry::cudf::test::AggregateProgramFixture fixture;

  fixture.fields[1] = fixture.fields[0];
  fixture.fields[2] = fixture.fields[0];
  fixture.boundaries[2].ordering = CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS;
  fixture.boundaries[2].field_offset = 1;
  fixture.boundaries[2].field_count = 1;
  fixture.boundaries[3].field_offset = 2;
  fixture.boundaries[3].field_count = 1;
  fixture.boundaries[3].semantic_offset = 16;

  auto& sort = fixture.operations[2];
  sort.operation_kind = CUGEO_GEOMETRY_CUDF_OP_SORT;
  sort.subject_id = 11;
  sort.input0 = 10;
  sort.input1 = 1;
  sort.input2 = 0;
  sort.reference_count = 1;
  sort.semantic_count = 4;
  auto& result = fixture.operations[3];
  result.reference_offset = 1;
  result.semantic_offset = 18;
  result.semantic_count = 4;

  fixture.references[0].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
  fixture.references[0].id = 20;
  fixture.references[0].auxiliary =
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_SORT_DESCENDING} << 32) | CUGEO_GEOMETRY_CUDF_NULLS_FIRST;

  auto reset = [&](std::size_t index) {
    fixture.semantics[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
  };
  for (std::size_t index = 10; index < 22; ++index) reset(index);
  auto domain = [&](std::size_t index) {
    fixture.semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    fixture.semantics[index].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    fixture.semantics[index].arguments[0] = 11;
  };
  auto row = [&](std::size_t index) {
    fixture.semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
    fixture.semantics[index].tag = CUGEO_GEOMETRY_CUDF_ROW_PRESERVE;
    fixture.semantics[index].arguments[0] = 10;
  };
  auto capability = [&](std::size_t index, std::uint32_t operation,
                        std::uint64_t ordering, std::uint32_t inputs,
                        std::uint32_t outputs, bool caller) {
    auto& record = fixture.semantics[index];
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    record.tag = operation;
    record.arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    record.arguments[1] = ordering;
    record.arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT;
    record.arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    record.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    record.arguments[6] =
        CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
        (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8) |
        (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                              : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM}
         << 16);
    record.arguments[7] = (std::uint64_t{inputs} << 32) | outputs;
  };
  auto value = [&](std::size_t index, std::uint32_t kind,
                   std::uint64_t ordinal) {
    auto& record = fixture.semantics[index];
    record.kind = kind;
    record.tag = 2;
    record.arguments[0] = ordinal;
    record.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    record.arguments[2] = 1;
    record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    record.text0 =
        cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
  };

  domain(10);
  row(11);
  capability(12, CUGEO_GEOMETRY_CUDF_OP_SORT, CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS, 2, 1, false);
  value(13, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
  value(14, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1);
  value(15, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
  domain(16);
  row(17);
  capability(18, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, 1, 1, true);
  value(19, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
  value(20, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
  fixture.semantics[21].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
  fixture.semantics[21].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
  fixture.semantics[21].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  fixture.semantics[21].text0 = cugeo::geometry::cudf::test::bytes(
      fixture.contract.data(), fixture.contract.size());
  fixture.semantics[21].text1 =
      cugeo::geometry::cudf::test::bytes(fixture.seal.data(), fixture.seal.size());

  fixture.descriptor.field_count = 3;
  fixture.descriptor.reference_count = 1;
  fixture.descriptor.semantic_count = 22;

  auto preflight = validate_program_records(
      fixture.descriptor, std::pmr::get_default_resource());
  assert(preflight.build_execution_schema);
  ProgramExecutionSchema schema(std::pmr::get_default_resource(),
                                fixture.descriptor);
  assert(schema.operations().size() == 4);
  auto const& ingested = schema.operations()[2];
  assert(ingested.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SORT);
  assert(ingested.subject_id == 11);
  assert(ingested.input0 == 10);
  assert(ingested.input1 == 1);
  assert(ingested.input2 == 0);
  assert(ingested.ordering == CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS);
  assert(ingested.row_behavior == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT);
  assert(schema.result().source_subject_id == 11);
  assert(schema.result().row_identity_kind == CUGEO_GEOMETRY_CUDF_ROW_PRESERVE);
  assert(schema.result().row_identity0 == 10);
}

}

int main() {
  expression_schema_is_complete_owned_and_canonical();
  relation_and_unit_results_are_extracted();
  fixed_width_literal_payload_is_owned_exactly();
  geometry_wkt_literal_contract_is_fail_closed_and_owned();
  canonical_date_trunc_cache_uses_occurrence_subject_namespace();
  standalone_sort_is_validated_and_ingested_with_exact_lineage();
}
