// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <string.h>
#include "api_boundary.hpp"
#include "context_core.hpp"
#include "equality_projection_fixture.hpp"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"
#include "program_validation_support.hpp"
#include "read_binding_validation.hpp"
#include "scalar_qualification_program.hpp"
#include "stage_program_builder.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::StatusError;

cugeo_geometry_cudf_status validate_descriptor(cugeo_geometry_cudf_digest256 const& backend,
                                 cugeo_geometry_cudf_program_desc const& descriptor);

void unit_record_contracts() {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  sb::StageProgramBuilder builder;
  auto const backend = cugeo::geometry::cudf::test::digest(0x22);
  builder.set_backend_digest(backend);
  auto const unit = builder.unit();
  builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  builder.result(builder.project(unit, {builder.literal(sb::int64(false), true, 7)},
      {{1, "v", sb::int64(false)}}));
  auto const& descriptor = builder.finish();
  assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto& operation = builder.operations().front();
  for (auto* input : {&operation.input0, &operation.input1, &operation.input2}) {
    *input = 1;
    assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
    *input = 0;
  }
  auto& capability = builder.semantics()[operation.semantic_offset];
  capability.arguments[7] = std::uint64_t{1} << 32;
  assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  capability.arguments[7] = 0;
  auto const row = std::find_if(builder.semantics().begin(), builder.semantics().end(),
      [](auto const& r) { return r.kind == CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY && r.tag == CUGEO_GEOMETRY_CUDF_ROW_UNIT; });
  assert(row != builder.semantics().end());
  row->arguments[1] = 1;
  assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  row->arguments[1] = 0;
  assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

void geometry_input_record_contracts() {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  for (std::int32_t const srid : {0, 1, 3857, 4326, 999999}) {
    sb::StageProgramBuilder builder;
    auto const backend = cugeo::geometry::cudf::test::digest(0x22);
    builder.set_backend_digest(backend);
    auto const read = builder.read("input", "rows", {
        {1, "id", sb::int64(false)},
        {2, "left", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, srid)},
        {3, "right", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, 4326)}});
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const filtered = builder.filter(read, sb::dwithin(builder,
        builder.field_in(read, 2), builder.field_in(read, 3),
        builder.literal(sb::float64(false), true, sb::float_bits(5.0))));
    builder.result(filtered);
    auto const& descriptor = builder.finish();
    assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    bool checked_geometry = false;
    for (auto& value : builder.semantics()) {
      if ((value.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT && value.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) ||
          value.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) continue;
      auto reject_fact = [&](auto mutate) {
        auto const saved = value;
        mutate(value);
        assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
        value = saved;
      };
      reject_fact([](auto& record) { record.geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON; });
      reject_fact([](auto& record) { record.geometry_srid ^= 1; });
      reject_fact([](auto& record) { record.geometry_flags ^= 1; });
      reject_fact([](auto& record) { record.geometry_flags ^= 1u << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT; });
      reject_fact([](auto& record) { record.geometry_flags |= std::uint64_t{1} << 6; });
      reject_fact([](auto& record) { record.geometry_flags |= std::uint64_t{1} << 40; });
      auto const family_mask = value.geometry_family_mask;
      value.geometry_family_mask = 0;
      assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
      value.geometry_family_mask = family_mask;
      checked_geometry = true;
      break;
    }
    assert(checked_geometry);
    bool checked_read = false;
    for (auto& mapping : builder.semantics()) {
      if (mapping.kind != CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD || mapping.arguments[1] != 2) continue;
      mapping.arguments[3] ^= 1;
      assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
      mapping.arguments[3] ^= 1;
      checked_read = true;
      break;
    }
    assert(checked_read);
    auto const& read_op = descriptor.operations[0];
    assert(read_op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ);
    std::vector<cugeo_geometry_cudf_semantic_record> records(descriptor.semantics + read_op.semantic_offset,
        descriptor.semantics + read_op.semantic_offset + read_op.semantic_count);
    auto check_read = [&]() -> cugeo_geometry_cudf_status {
      std::size_t text_total{};
      for (auto const& record : records)
        cugeo::geometry::cudf::detail::program_validation::validate_semantic(record, text_total);
      try {
        cugeo::geometry::cudf::detail::ReadBindingValidator validator(std::pmr::get_default_resource());
        validator.validate(read_op, records, false, {}, {});
        return CUGEO_GEOMETRY_CUDF_SUCCESS;
      } catch (StatusError const& error) { return error.status(); }
    };
    assert(check_read() == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto const outputs = static_cast<std::uint32_t>(records[0].arguments[7]);
    records.pop_back();
    --records[1 + outputs].arguments[1];
    assert(check_read() == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
    auto old = descriptor;
    old.contract_digest[0] ^= 1;
    old.stages = reinterpret_cast<cugeo_geometry_cudf_program_stage const*>(1);
    old.operations = reinterpret_cast<cugeo_geometry_cudf_program_operation const*>(1);
    assert(validate_descriptor(backend, old) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
    std::fill_n(old.contract_digest, 64, 0);
    assert(validate_descriptor(backend, old) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
}

void ordinate_geometry_contracts() {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  for (std::int32_t const srid : {0, 4326}) {
    for (std::uint32_t const families : std::array<std::uint32_t, 3>{CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
         CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON}) {
      sb::StageProgramBuilder builder;
      auto const backend = cugeo::geometry::cudf::test::digest(0x22);
      builder.set_backend_digest(backend);
      auto const read = builder.read("input", "rows", {{1, "g", sb::geometry(families, true, true, srid)}});
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const x = sb::st_x(builder, builder.field_in(read, 1));
      builder.result(builder.project(read, {x}, {{2, "x", sb::float64(true)}}));
      auto const& descriptor = builder.finish();
      assert(validate_descriptor(backend, descriptor) ==
          ((families & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH));
      bool examined = false;
      for (auto& record : builder.semantics()) {
        if (record.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT || record.arguments[1] != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) continue;
        auto const saved = record;
        record.arguments[2] ^= 1;
        assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
        record = saved;
        std::string hex(reinterpret_cast<char const*>(record.text0.data), record.text0.size);
        hex[0] = hex[0] == '0' ? '1' : '0';
        record.text0 = cugeo::geometry::cudf::test::bytes(hex.data(), hex.size());
        assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
        record = saved;
        examined = true;
        break;
      }
      assert(examined);
      for (auto& record : builder.semantics()) {
        if ((record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT || record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) &&
            record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
          record.geometry_family_mask = 0;
          record.geometry_srid = 0;
          record.geometry_flags = 0;
        }
      }
      assert(validate_descriptor(backend, descriptor) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
    }
  }
}

cugeo_geometry_cudf_status validate_descriptor(cugeo_geometry_cudf_digest256 const& backend,
                                 cugeo_geometry_cudf_program_desc const& descriptor) {
  cugeo_geometry_cudf_context* context = nullptr;
  try {
    context = cugeo::geometry::cudf::detail::create_test_context(
        backend, std::pmr::get_default_resource());
    (void)cugeo::geometry::cudf::detail::validate_program(
        *context, descriptor, std::pmr::get_default_resource());
    context->release();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    if (context != nullptr) context->release();
    return error.status();
  }
}

template <typename Fixture>
cugeo_geometry_cudf_status validate(Fixture& fixture) {
  if constexpr (requires { fixture.base.backend; }) {
    return validate_descriptor(fixture.base.backend, fixture.descriptor);
  } else {
    return validate_descriptor(fixture.backend, fixture.descriptor);
  }
}

// Stage-program record contracts: every stage names an implementation and an
// output kind, and the stages partition the operations.
void stage_route_partition_contracts() {
  using cugeo::geometry::cudf::detail::validate_program_records;
  using cugeo::geometry::cudf::test::StageMergedProgramFixture;
  using cugeo::geometry::cudf::test::UnitProgramFixture;
  auto* resource = std::pmr::get_default_resource();
  {
    UnitProgramFixture fixture;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(validate_program_records(fixture.descriptor, resource).build_execution_schema);
  }
  {
    StageMergedProgramFixture fixture;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(validate_program_records(fixture.descriptor, resource).build_execution_schema);
  }
  for (std::size_t stage = 0; stage < 2; ++stage) {
    UnitProgramFixture fixture;
    fixture.stages[stage].implementation = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  // Implementations and output kinds are the values api.h declares: 11, 12,
  // 13, 15, 16, 19, 20, 21, 22 and 23 lie inside the declared span and are
  // declared by no enumerator.
  static_assert(CUGEO_GEOMETRY_CUDF_IMPL_UNIT + 1 == 26);
  static_assert(CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1 == 9);
  for (std::uint64_t implementation : {std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN},
                                       std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_WINDOW},
                                       std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_UNIT}}) {
    StageMergedProgramFixture fixture;
    fixture.stages[0].implementation = implementation;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  // 11, 12, 13, 15, 16, 19, 20, 21, 22 and 23, inside the range and named by no
  // implementation, a value past the last, and the largest.
  for (std::uint64_t implementation :
       {std::uint64_t{11}, std::uint64_t{12}, std::uint64_t{13}, std::uint64_t{15},
        std::uint64_t{16}, std::uint64_t{19}, std::uint64_t{20}, std::uint64_t{21},
        std::uint64_t{22}, std::uint64_t{23},
        std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_UNIT} + 1, ~std::uint64_t{0}}) {
    StageMergedProgramFixture fixture;
    fixture.stages[0].implementation = implementation;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.stages[0].output_kind = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.stages[1].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  // The v8 implementation and PAIRS are in range: record validation admits
  // them (the stage executor refuses them as NOT_EXECUTABLE), and only
  // RESULT may be the terminal stage.
  for (std::uint64_t implementation : {std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN}}) {
    for (std::uint64_t kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS; kind <= CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS;
         ++kind) {
      if (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT) continue;
      StageMergedProgramFixture fixture;
      fixture.stages[0].implementation = implementation;
      fixture.stages[0].output_kind = kind;
      assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    }
    UnitProgramFixture fixture;
    fixture.stages[1].implementation = implementation;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }

  {
    StageMergedProgramFixture fixture;
    fixture.descriptor.struct_size = 7u;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.stages[0].struct_size = 7u;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    UnitProgramFixture fixture;
    fixture.descriptor.struct_size = 7u;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  for (unsigned field = 0; field < 64; ++field) {
    StageMergedProgramFixture stage_fixture;
    stage_fixture.descriptor.contract_digest[field] ^= 1;
    assert(validate(stage_fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
    UnitProgramFixture unit_fixture;
    unit_fixture.descriptor.contract_digest[field] ^= 1;
    assert(validate(unit_fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  // The RESULT stage is exactly the last stage and outputs RESULT.
  {
    UnitProgramFixture fixture;
    fixture.stages[1].implementation = CUGEO_GEOMETRY_CUDF_IMPL_PROJECT;
    fixture.stages[1].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    UnitProgramFixture fixture;
    fixture.stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    fixture.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.stages[1].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  // The RESULT stage owns exactly one operation, of kind RESULT: a RESULT
  // stage owning the whole program (Unit then Result) is rejected.
  {
    UnitProgramFixture fixture;
    fixture.stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    fixture.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
    fixture.stages[0].operation_count = 2;
    fixture.descriptor.stage_count = 1;
    fixture.descriptor.boundary_count = 1;
    fixture.descriptor.stage_input_count = 0;
    fixture.descriptor.stage_inputs = nullptr;
    fixture.boundaries[0] = fixture.boundaries[1];
    fixture.boundaries[0].boundary_id = 0;
    fixture.boundaries[0].semantic_offset = 0;
    fixture.semantics = {fixture.semantics[3], fixture.semantics[4],
                              fixture.semantics[2], fixture.semantics[5],
                              fixture.semantics[6], {}, {}};
    fixture.descriptor.semantic_count = 5;
    fixture.operations[1].stage_id = 0;
    fixture.operations[1].operation_index = 1;
    fixture.operations[1].semantic_offset = 3;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    // A single-operation RESULT stage whose operation is a Unit, not a
    // Result: Unit -> Unit with the Unit capability record in both places.
    UnitProgramFixture fixture;
    fixture.operations[1] = fixture.operations[0];
    fixture.operations[1].stage_id = 1;
    fixture.operations[1].semantic_offset = 5;
    fixture.semantics[5] = fixture.semantics[2];
    fixture.descriptor.semantic_count = 6;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  // Partition: contiguous, nonempty runs covering every operation once.
  {
    StageMergedProgramFixture fixture;
    fixture.stages[0].operation_count = 3;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    // A run that overruns the operation count.
    StageMergedProgramFixture fixture;
    fixture.stages[0].operation_count = 6;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    UnitProgramFixture fixture;
    fixture.stages[1].operation_count = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    UnitProgramFixture fixture;
    fixture.stages[1].operation_offset = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.operations[1].operation_index = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    StageMergedProgramFixture fixture;
    fixture.operations[1].stage_id = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    // Operation records must follow the stage boundary's, in run order.
    StageMergedProgramFixture fixture;
    fixture.operations[1].semantic_offset = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    // Stage inputs name earlier stages only.
    StageMergedProgramFixture fixture;
    fixture.stage_inputs[0] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    UnitProgramFixture fixture;
    fixture.stages[1].demand_offset = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  // Stage flags: CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED only, never on the RESULT stage.
  {
    UnitProgramFixture fixture;
    fixture.stages[0].flags = CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED << 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    UnitProgramFixture fixture;
    fixture.stages[1].flags = CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    UnitProgramFixture fixture;
    fixture.stages[0].flags = CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
}

void descriptor_and_pointer_contracts() {
  cugeo::geometry::cudf::test::UnitProgramFixture fixture;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  fixture.descriptor.struct_size -= 1;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  fixture.descriptor.struct_size = sizeof(cugeo_geometry_cudf_program_desc);
  fixture.descriptor.struct_size += 1;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  fixture.descriptor.struct_size = sizeof(fixture.descriptor);
  fixture.descriptor.reserved[3] = 1;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  fixture.descriptor.reserved[3] = 0;

  fixture.descriptor.stage_inputs = nullptr;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  fixture.descriptor.stage_inputs = fixture.stage_inputs.data();
  fixture.descriptor.field_count = 0;
  cugeo_geometry_cudf_program_field unused{};
  fixture.descriptor.fields = &unused;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  fixture.descriptor.fields = nullptr;

  fixture.descriptor.stage_count = CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS + std::uint64_t{1};
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
}

void rich_baseline_contracts() {
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

void aggregate_count_contracts() {
  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    // Count record and aggregate-reference kinds must be paired exactly.
    fixture.semantics[16].arguments[1] = CUGEO_GEOMETRY_CUDF_COUNT_VALID;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    fixture.references[1].auxiliary = CUGEO_GEOMETRY_CUDF_COUNT_ROWS;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    // Sum-of-signed-ones is canonical only for CountRows.
    fixture.semantics[17].arguments[2] = CUGEO_GEOMETRY_CUDF_COUNT_SIGNED_I64_ONES;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
}

struct CollectFixture {
  cugeo::geometry::cudf::test::AggregateProgramFixture program;
  std::array<std::uint8_t, 64> result_digest_text{};

  CollectFixture() {
    constexpr char digits[] = "0123456789abcdef";
    auto const& argument_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, 1);
    auto const result_digest = cugeo::geometry::cudf::test::digest(0x91);
    for (std::size_t byte = 0; byte < 32; ++byte) {
      result_digest_text[byte * 2] = digits[result_digest.bytes[byte] >> 4u];
      result_digest_text[byte * 2 + 1] =
          digits[result_digest.bytes[byte] & 0x0fu];
    }
    auto const argument_text =
        cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, 1);
    auto const result_text = cugeo_geometry_cudf_bytes{result_digest_text.data(),
                                         result_digest_text.size()};

    auto set_field = [](cugeo_geometry_cudf_program_field& field,
                        cugeo_geometry_cudf_digest256 const& digest) {
      field.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      field.nullable = 1;
      field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
      field.type_digest = digest;
    };
    set_field(program.fields[0], argument_digest);
    set_field(program.fields[2], result_digest);
    set_field(program.fields[4], result_digest);
    cugeo::geometry::cudf::test::store_digest_words(program.semantics[5].arguments + 3,
                                           argument_digest);

    auto set_value = [&](std::size_t index, cugeo_geometry_cudf_bytes digest_text) {
      auto& value = program.semantics[index];
      value.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      value.arguments[2] = 1;
      value.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
      value.text0 = digest_text;
    };
    for (auto index : {3u, 8u, 9u, 13u}) set_value(index, argument_text);
    for (auto index : {15u, 22u, 24u}) set_value(index, result_text);

    program.references[1].auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY;
    auto& collect = program.semantics[17];
    collect.kind = CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY;
    collect.tag = 1;
    collect.arguments[0] = 1;
    collect.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    collect.arguments[2] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    collect.arguments[3] = 1;
    collect.arguments[4] = 1;
    collect.arguments[5] = 1;
    collect.arguments[6] = 1;
    collect.arguments[7] = 0;
    collect.text0 = argument_text;
    collect.text1 = result_text;
  }
};

void aggregate_collect_geometry_contracts() {
  {
    CollectFixture fixture;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    CollectFixture fixture;
    fixture.program.semantics[17].arguments[4] = 0;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    CollectFixture fixture;
    fixture.program.references[1].auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    CollectFixture fixture;
    fixture.program.semantics[17].text0 =
        fixture.program.semantics[17].text1;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    CollectFixture fixture;
    fixture.program.semantics[15].text0 =
        fixture.program.semantics[17].text0;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
}

struct FloatAverageFixture {
  cugeo::geometry::cudf::test::AggregateProgramFixture program;

  FloatAverageFixture() {
    auto const& input_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 1);
    auto const& output_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 1);
    auto const input_text =
        cugeo::geometry::cudf::test::fixture_type_digest_text(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 1);
    auto const output_text = input_text;

    for (auto index : {0u}) {
      program.fields[index].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
      program.fields[index].nullable = 1;
      program.fields[index].type_digest = input_digest;
    }
    for (auto index : {2u, 4u}) {
      program.fields[index].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
      program.fields[index].nullable = 1;
      program.fields[index].type_digest = output_digest;
    }
    cugeo::geometry::cudf::test::store_digest_words(program.semantics[5].arguments + 3,
                                           input_digest);

    auto set_value = [&](std::size_t index, std::uint32_t nullable,
                         cugeo_geometry_cudf_bytes digest_text) {
      auto& value = program.semantics[index];
      value.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
      value.arguments[2] = nullable;
      value.text0 = digest_text;
    };
    for (auto index : {3u, 8u, 9u, 13u}) set_value(index, 1, input_text);
    for (auto index : {15u, 22u, 24u}) set_value(index, 1, output_text);

    program.references[1].auxiliary = CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE;
    auto& average = program.semantics[17];
    average.kind = CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE;
    average.tag = 1;
    average.arguments[0] = 1;
    average.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    average.arguments[2] = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    average.arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8;
    average.arguments[4] = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW;
    average.arguments[5] = 1;
    average.arguments[6] = 1;
    average.arguments[7] = 0;
    average.text0 = input_text;
    average.text1 = output_text;
  }
};

void aggregate_float8_average_contracts() {
  {
    FloatAverageFixture fixture;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    FloatAverageFixture fixture;
    fixture.program.semantics[17].arguments[4] =
        CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    FloatAverageFixture fixture;
    fixture.program.semantics[17].arguments[3] =
        CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  // Both Float8 summation modes are valid records; any other value is not.
  {
    FloatAverageFixture fixture;
    fixture.program.semantics[17].arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    FloatAverageFixture fixture;
    fixture.program.semantics[17].arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8 + 1;
    assert(validate(fixture.program) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
}

struct KnnProgramFixture {
  std::array<char, 4> left_source{{'l', 'e', 'f', 't'}};
  std::array<char, 5> right_source{{'r', 'i', 'g', 'h', 't'}};
  std::array<char, 4> row_domain{{'r', 'o', 'w', 's'}};
  std::array<char, 5> left_name{{'q', 'u', 'e', 'r', 'y'}};
  std::array<char, 6> right_name{{'t', 'a', 'r', 'g', 'e', 't'}};
  std::array<char, 8> contract{{'c', 'o', 'n', 't', 'r', 'a', 'c', 't'}};
  std::array<char, 4> seal{{'s', 'e', 'a', 'l'}};
  std::array<std::uint8_t, 64> query_digest_text{};
  std::array<std::uint8_t, 64> target_digest_text{};
  std::array<cugeo_geometry_cudf_program_stage, 6> stages{};
  std::array<std::uint32_t, 7> stage_inputs{{0, 2, 0, 1, 2, 3, 4}};
  std::array<cugeo_geometry_cudf_program_boundary, 6> boundaries{};
  std::array<cugeo_geometry_cudf_program_field, 6> fields{};
  std::array<cugeo_geometry_cudf_program_operation, 6> operations{};
  std::array<cugeo_geometry_cudf_program_reference, 2> references{};
  std::array<cugeo_geometry_cudf_semantic_record, 38> semantics{};
  cugeo_geometry_cudf_program_desc descriptor{};
  cugeo_geometry_cudf_digest256 backend{cugeo::geometry::cudf::test::digest(0x22)};

  KnnProgramFixture() {
    auto const query_digest =
        *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 1u, true, true, 0, false);
    auto const target_digest =
        *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 1u, true, false, 0, false);
    auto encode_digest = [](cugeo_geometry_cudf_digest256 const& digest,
                            std::array<std::uint8_t, 64>& encoded) {
      constexpr char digits[] = "0123456789abcdef";
      for (std::size_t index = 0; index < 32; ++index) {
        encoded[index * 2] = digits[digest.bytes[index] >> 4u];
        encoded[index * 2 + 1] = digits[digest.bytes[index] & 0x0fu];
      }
    };
    encode_digest(query_digest, query_digest_text);
    encode_digest(target_digest, target_digest_text);
    for (std::size_t index = 0; index < stages.size(); ++index) {
      stages[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_stage);
      stages[index].stage_id = static_cast<std::uint32_t>(index);
      stages[index].output_boundary_id = static_cast<std::uint32_t>(index);
      stages[index].operation_offset = index;
      stages[index].operation_count = 1;
    }
    stages[1].input_count = 1;
    stages[2].input_offset = 1;
    stages[3].input_offset = 1;
    stages[3].input_count = 1;
    stages[4].input_offset = 2;
    stages[4].input_count = 4;
    stages[5].input_offset = 6;
    stages[5].input_count = 1;

    for (std::size_t index = 0; index < boundaries.size(); ++index) {
      boundaries[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_boundary);
      boundaries[index].boundary_id = static_cast<std::uint32_t>(index);
      boundaries[index].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      boundaries[index].domain_digest =
          cugeo::geometry::cudf::test::digest(static_cast<std::uint8_t>(0x30 + index));
    }
    boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[0].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[0].domain0 = 10;
    boundaries[0].field_count = 1;
    boundaries[0].semantic_count = 2;
    boundaries[1].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[1].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[1].field_offset = 1;
    boundaries[1].semantic_offset = 6;
    boundaries[1].semantic_count = 1;
    boundaries[2].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[2].ordering = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    boundaries[2].domain0 = 20;
    boundaries[2].field_offset = 1;
    boundaries[2].field_count = 1;
    boundaries[2].semantic_offset = 10;
    boundaries[2].semantic_count = 2;
    boundaries[3].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    boundaries[3].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[3].field_offset = 2;
    boundaries[3].semantic_offset = 16;
    boundaries[3].semantic_count = 1;
    boundaries[4].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[4].ordering = CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS;
    boundaries[4].domain0 = 30;
    boundaries[4].field_offset = 2;
    boundaries[4].field_count = 2;
    boundaries[4].semantic_offset = 20;
    boundaries[4].semantic_count = 2;
    boundaries[5].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS;
    boundaries[5].ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    boundaries[5].domain0 = 30;
    boundaries[5].field_offset = 4;
    boundaries[5].field_count = 2;
    boundaries[5].semantic_offset = 30;
    boundaries[5].semantic_count = 2;

    auto set_field = [&](std::size_t index, std::uint32_t id,
                         cugeo_geometry_cudf_bytes name, std::uint32_t nullable,
                         cugeo_geometry_cudf_digest256 const& digest) {
      fields[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
      fields[index].field_id = id;
      fields[index].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      fields[index].nullable = nullable;
      fields[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
      fields[index].name = name;
      fields[index].type_digest = digest;
    };
    auto left_bytes = cugeo::geometry::cudf::test::bytes(left_name.data(), left_name.size());
    auto right_bytes = cugeo::geometry::cudf::test::bytes(right_name.data(), right_name.size());
    set_field(0, 100, left_bytes, 1, query_digest);
    set_field(1, 200, right_bytes, 0, target_digest);
    set_field(2, 100, left_bytes, 1, query_digest);
    set_field(3, 200, right_bytes, 0, target_digest);
    set_field(4, 100, left_bytes, 1, query_digest);
    set_field(5, 200, right_bytes, 0, target_digest);

    for (std::size_t index = 0; index < operations.size(); ++index) {
      operations[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
      operations[index].stage_id = static_cast<std::uint32_t>(index);
      operations[index].semantic_digest =
          cugeo::geometry::cudf::test::digest(static_cast<std::uint8_t>(0x50 + index));
    }
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[0].semantic_name =
        cugeo::geometry::cudf::test::bytes(left_source.data(), left_source.size());
    operations[0].subject_id = 10;
    operations[0].semantic_offset = 2;
    operations[0].semantic_count = 4;
    operations[1].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[1].subject_id = 1000;
    operations[1].input0 = 100;
    operations[1].semantic_offset = 7;
    operations[1].semantic_count = 3;
    operations[2].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    operations[2].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    operations[2].semantic_name =
        cugeo::geometry::cudf::test::bytes(right_source.data(), right_source.size());
    operations[2].subject_id = 20;
    operations[2].semantic_offset = 12;
    operations[2].semantic_count = 4;
    operations[3].operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    operations[3].subject_id = 2000;
    operations[3].input0 = 200;
    operations[3].semantic_offset = 17;
    operations[3].semantic_count = 3;
    operations[4].operation_kind = CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN;
    operations[4].subject_id = 30;
    operations[4].input0 = 10;
    operations[4].input1 = 20;
    operations[4].reference_count = 2;
    operations[4].semantic_offset = 22;
    operations[4].semantic_count = 8;
    operations[5].operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    operations[5].subject_id = 30;
    operations[5].input0 = CUGEO_GEOMETRY_CUDF_REF_RELATION;
    operations[5].reference_offset = 2;
    operations[5].semantic_offset = 32;
    operations[5].semantic_count = 6;

    for (auto& reference : references) {
      reference = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference);
      reference.kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    }
    references[0].id = 1000;
    references[1].id = 2000;

    for (auto& record : semantics) {
      record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    }
    auto domain = [&](std::size_t index, std::uint64_t relation) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
      semantics[index].arguments[0] = relation;
    };
    auto row_source = [&](std::size_t index, std::uint64_t relation,
                          cugeo_geometry_cudf_bytes source) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_ROW_SOURCE;
      semantics[index].arguments[0] = relation;
      semantics[index].text0 = source;
      semantics[index].text1 =
          cugeo::geometry::cudf::test::bytes(row_domain.data(), row_domain.size());
    };
    auto row_join = [&](std::size_t index) {
      semantics[index].kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY;
      semantics[index].tag = CUGEO_GEOMETRY_CUDF_ROW_JOIN;
      semantics[index].arguments[0] = 10;
      semantics[index].arguments[1] = 20;
    };
    auto capability = [&](std::size_t index, std::uint32_t operation,
                          std::uint64_t domain_kind, std::uint64_t ordering,
                          std::uint64_t row, std::uint64_t extension,
                          std::uint64_t nulls, std::uint32_t inputs,
                          std::uint32_t outputs, bool caller = false) {
      auto& record = semantics[index];
      record.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
      record.tag = operation;
      record.arguments[0] = domain_kind;
      record.arguments[1] = ordering;
      record.arguments[2] = row;
      record.arguments[3] = extension;
      record.arguments[4] = nulls;
      record.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
      record.arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE |
          (std::uint64_t{CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE} << 8u) |
          (std::uint64_t{caller ? CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM
                                : CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM} << 16u);
      record.arguments[7] = (std::uint64_t{inputs} << 32u) | outputs;
    };
    auto value = [&](std::size_t index, std::uint32_t kind,
                     std::uint64_t ordinal, std::uint32_t nullable = 1) {
      auto& record = semantics[index];
      record.kind = kind;
      record.tag = 2;
      record.arguments[0] = ordinal;
      record.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      record.arguments[2] = nullable;
      record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      record.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
      record.text0 = nullable != 0
                         ? cugeo_geometry_cudf_bytes{query_digest_text.data(),
                                       query_digest_text.size()}
                         : cugeo_geometry_cudf_bytes{target_digest_text.data(),
                                       target_digest_text.size()};
    };

    auto left_source_bytes =
        cugeo::geometry::cudf::test::bytes(left_source.data(), left_source.size());
    auto right_source_bytes =
        cugeo::geometry::cudf::test::bytes(right_source.data(), right_source.size());
    domain(0, 10);
    row_source(1, 10, left_source_bytes);
    capability(2, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, 0, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
               0, 1);
    value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    cugeo::geometry::cudf::test::set_read_binding(
        semantics.data() + 4, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, left_source_bytes,
        cugeo::geometry::cudf::test::bytes(row_domain.data(), row_domain.size()),
        std::span<cugeo_geometry_cudf_program_field const>{fields.data(), 1});
    domain(6, 10);
    capability(7, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
               CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
               0, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1);
    value(8, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
    value(9, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    domain(10, 20);
    row_source(11, 20, right_source_bytes);
    capability(12, CUGEO_GEOMETRY_CUDF_OP_READ, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS, CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
               CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE, 0, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
               0, 1);
    value(13, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, 0);
    cugeo::geometry::cudf::test::set_read_binding(
        semantics.data() + 14, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, right_source_bytes,
        cugeo::geometry::cudf::test::bytes(row_domain.data(), row_domain.size()),
        std::span<cugeo_geometry_cudf_program_field const>{fields.data() + 1, 1});
    domain(16, 20);
    capability(17, CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
               CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
               0, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 1, 1);
    value(18, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, 0);
    value(19, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, 0);
    domain(20, 30);
    row_join(21);
    capability(22, CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN, CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
               CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN,
               CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE, CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY,
               4, 2);
    for (std::size_t ordinal = 0; ordinal < 4; ++ordinal) {
      value(23 + ordinal, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, ordinal,
            ordinal == 1 || ordinal == 3 ? 0 : 1);
    }
    value(27, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    value(28, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, 0);
    semantics[29].kind = CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN;
    semantics[29].tag = CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR;
    semantics[29].arguments[0] = 3;
    semantics[29].arguments[1] = CUGEO_GEOMETRY_CUDF_JOIN_INNER;
    semantics[29].arguments[2] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    semantics[29].arguments[3] = 1;
    semantics[29].arguments[4] = 1;
    domain(30, 30);
    row_join(31);
    capability(32, CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
               CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
               0, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY, 2, 2, true);
    value(33, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0);
    value(34, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, 0);
    value(35, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0);
    value(36, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 1, 0);
    semantics[37].kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    semantics[37].tag = CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT;
    semantics[37].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    semantics[37].text0 =
        cugeo::geometry::cudf::test::bytes(contract.data(), contract.size());
    semantics[37].text1 = cugeo::geometry::cudf::test::bytes(seal.data(), seal.size());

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
    descriptor.canonical_plan_digest = cugeo::geometry::cudf::test::digest(0x71);
    descriptor.declaration_digest = cugeo::geometry::cudf::test::digest(0x72);
    descriptor.physical_program_seal = cugeo::geometry::cudf::test::digest(0x74);
    descriptor.result_contract_digest = cugeo::geometry::cudf::test::digest(0x75);
    descriptor.required_backend_digest = backend;
    cugeo::geometry::cudf::test::assign_single_operation_stages(stages, operations);
  }
};

cugeo_geometry_cudf_status validate_knn_records(KnnProgramFixture& fixture) {
  try {
    (void)cugeo::geometry::cudf::detail::validate_program_records(
        fixture.descriptor, std::pmr::get_default_resource());
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

void knn_descriptor_contracts() {
  {
    KnnProgramFixture fixture;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    KnnProgramFixture fixture;
    fixture.semantics[29].arguments[0] = 0;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    KnnProgramFixture fixture;
    fixture.semantics[29].arguments[3] = 0;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  // The KNN null contracts: either one on KNN_JOIN, neither elsewhere (a
  // cross-contract mismatch), and nothing past the last (an invalid record).
  {
    KnnProgramFixture fixture;
    fixture.semantics[22].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    KnnProgramFixture fixture;
    fixture.semantics[22].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    KnnProgramFixture fixture;
    fixture.semantics[22].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST + 1;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  for (std::uint64_t const nulls : {std::uint64_t{CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY},
                                    std::uint64_t{CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST}}) {
    KnnProgramFixture fixture;
    fixture.semantics[2].arguments[4] = nulls;
    assert(validate_knn_records(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    KnnProgramFixture fixture;
    auto preflight = cugeo::geometry::cudf::detail::validate_program_records(
        fixture.descriptor, std::pmr::get_default_resource());
    preflight.build_execution_schema = false;
    auto* context = cugeo::geometry::cudf::detail::create_test_context(
        fixture.backend, std::pmr::get_default_resource());
    auto* program = cugeo::geometry::cudf::detail::copy_program(
        context, fixture.descriptor, preflight, std::pmr::get_default_resource());
    assert(program->descriptor().semantics != fixture.semantics.data());
    assert(program->descriptor().semantics[29].kind == CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN);
    fixture.semantics[29] = {};
    fixture.references = {};
    assert(program->descriptor().semantics[29].kind == CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN);
    assert(program->descriptor().references[0].id == 1000);
    context->release();
    program->release();
  }
}

void exact_type_digest_is_bound_to_program_metadata() {
  auto set_source_type = [](cugeo::geometry::cudf::test::AggregateProgramFixture& fixture,
                            std::uint32_t logical_type,
                            std::int32_t decimal_precision,
                            std::int32_t decimal_scale,
                            std::uint32_t time_unit,
                            std::uint32_t timestamp_adjusted_to_utc) {
    auto const digest = cugeo::geometry::cudf::detail::canonical_value_type_digest(
        logical_type, decimal_precision, decimal_scale, time_unit,
        timestamp_adjusted_to_utc, 1);
    assert(digest.has_value());
    auto& field = fixture.fields[0];
    field.logical_type = logical_type;
    field.decimal_precision = decimal_precision;
    field.decimal_scale = decimal_scale;
    field.time_unit = time_unit;
    field.timestamp_adjusted_to_utc = timestamp_adjusted_to_utc;
    field.type_digest = *digest;
    std::fill(fixture.semantics[5].arguments + 3,
              fixture.semantics[5].arguments + 7, 0);
    cugeo::geometry::cudf::test::store_digest_words(
        fixture.semantics[5].arguments + 3, field.type_digest);
    for (auto index : {3u, 8u, 9u, 13u}) {
      auto& value = fixture.semantics[index];
      value.arguments[1] = logical_type;
      value.arguments[5] = static_cast<std::uint32_t>(decimal_precision);
      value.arguments[6] = static_cast<std::uint32_t>(decimal_scale);
      value.arguments[7] =
          (static_cast<std::uint64_t>(timestamp_adjusted_to_utc) << 32u) |
          time_unit;
      value.text0 = cugeo::geometry::cudf::test::fixture_type_digest_text(logical_type, 1);
    }
  };
  auto mutate_source_parameters = [](auto& fixture,
                                     std::int32_t decimal_scale,
                                     std::uint32_t time_unit) {
    fixture.fields[0].decimal_scale = decimal_scale;
    fixture.fields[0].time_unit = time_unit;
    for (auto index : {3u, 8u, 9u, 13u}) {
      fixture.semantics[index].arguments[6] =
          static_cast<std::uint32_t>(decimal_scale);
      fixture.semantics[index].arguments[7] =
          (static_cast<std::uint64_t>(
               fixture.fields[0].timestamp_adjusted_to_utc)
           << 32u) |
          time_unit;
    }
    // A caller can reseal the descriptor after a coordinated mutation. The
    // canonical ValueType digest must remain independently authoritative.
    fixture.descriptor.physical_program_seal =
        cugeo::geometry::cudf::test::digest(0x7f);
  };

  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    set_source_type(fixture, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 15, 5,
                    CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                    CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    mutate_source_parameters(fixture, 2, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::AggregateProgramFixture fixture;
    set_source_type(fixture, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0,
                    CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
                    CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    mutate_source_parameters(fixture, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
}

void read_binding_record_contracts() {
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[4].arguments[1] = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[5].arguments[0] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[5].arguments[2] = 101;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[4].arguments[6] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[5].arguments[7] = CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY + 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[5].arguments[7] = CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    std::fill(fixture.semantics[5].arguments + 3,
              fixture.semantics[5].arguments + 7, 0);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].semantic_name = cugeo::geometry::cudf::test::bytes("other", 5);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[1].text1 = cugeo::geometry::cudf::test::bytes("else", 4);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
}

void every_record_header_and_reserved_family() {
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.boundaries[0].struct_size -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.boundaries[0].struct_size += 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.boundaries[0].reserved[2] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].struct_size -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].struct_size += 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].flags = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].reserved[1] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].struct_size -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].struct_size += 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].reserved[2] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].reserved0 = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  for (cugeo_geometry_cudf_srid_source const source : {cugeo_geometry_cudf_srid_source{CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS},
                                         cugeo_geometry_cudf_srid_source{2}}) {
    // Only an ISO WKB or GeoArrow geometry field leaves its SRID to its
    // rows, and a source is one of the two the ABI names.
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].srid_source = source;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  for (auto const layout : {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
                            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
                            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR}) {
    using cugeo::geometry::cudf::detail::layout_srid_valid;
    assert(layout_srid_valid(layout, 0, CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS) ==
           (layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR));
    assert(!layout_srid_valid(layout, 4326, CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS));
    assert(!layout_srid_valid(layout, -1, CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS));
    assert(layout_srid_valid(layout, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED));
    assert(layout_srid_valid(layout, 4326, CUGEO_GEOMETRY_CUDF_SRID_DECLARED));
    assert(!layout_srid_valid(layout, -1, CUGEO_GEOMETRY_CUDF_SRID_DECLARED));
    assert(!layout_srid_valid(layout, 0, 2));
  }
  for (std::int32_t const srid : {4326, -1}) {
    // An ordinary field cannot carry a geometry SRID.
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].srid = srid;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.references[0].struct_size -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.references[0].struct_size += 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.references[0].flags = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.references[0].reserved[1] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[0].struct_size -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[0].struct_size += 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[0].flags = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[0].reserved0 = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[0].reserved[0] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
}

void rich_partition_topology_and_result_families() {
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.stages[3].stage_id = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.stages[3].operation_offset = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.stage_inputs[2] = 3;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.boundaries[2].boundary_id = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.boundaries[2].field_offset = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[3].operation_index = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[3].reference_offset = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.references[0].kind = CUGEO_GEOMETRY_CUDF_REF_FIELD;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[22].arguments[0] = CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[24].tag = CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.fields[0].nullable = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  }
}

void semantic_record_payload_families() {
  auto rejected = [](cugeo_geometry_cudf_semantic_record record) {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.semantics[0] = record;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  };
  auto record = [](std::uint32_t kind, std::uint32_t tag) {
    cugeo_geometry_cudf_semantic_record value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    value.kind = kind;
    value.tag = tag;
    return value;
  };
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN, CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR);
    value.arguments[0] = 1;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY, CUGEO_GEOMETRY_CUDF_PAIR_POSITIONAL);
    value.arguments[0] = CUGEO_GEOMETRY_CUDF_SIDE_LEFT;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY, CUGEO_GEOMETRY_CUDF_ROW_UNIT);
    value.arguments[1] = 1;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY, 1);
    value.arguments[2] = 1;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX, CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT);
    value.arguments[0] = CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32;
    value.arguments[1] = std::uint64_t{UINT32_MAX} + 1;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY, CUGEO_GEOMETRY_CUDF_OP_UNIT);
    value.arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS;
    value.arguments[1] = CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED;
    value.arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_UNIT;
    value.arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE;
    value.arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1);
    value.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    value.arguments[2] = 2;
    value.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    value.arguments[4] = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    value.arguments[0] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    value.arguments[1] = 1;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_COUNT, 1);
    value.arguments[1] = CUGEO_GEOMETRY_CUDF_COUNT_ROWS;
    value.arguments[2] = CUGEO_GEOMETRY_CUDF_COUNT_DIRECT;
    rejected(value);
  }
  for (auto const tag : {CUGEO_GEOMETRY_CUDF_REQUIREMENT_COMPATIBLE_CRS,
                         CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION,
                         CUGEO_GEOMETRY_CUDF_REQUIREMENT_PROFILE,
                         CUGEO_GEOMETRY_CUDF_REQUIREMENT_EQUAL_LENGTH,
                         CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE}) {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT, tag);
    value.arguments[1] = tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE ? CUGEO_GEOMETRY_CUDF_SIDE_LEFT : 0;
    value.arguments[3] = CUGEO_GEOMETRY_CUDF_GUARD_ALWAYS;
    value.arguments[4] = CUGEO_GEOMETRY_CUDF_ERROR_DESCRIPTOR_BINDING;
    constexpr std::string_view property = "spatial:axis";
    if (tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION)
      value.text0 = {reinterpret_cast<std::uint8_t const*>(property.data()), property.size()};
    auto const profile = cugeo::geometry::cudf::detail::kSemanticProfileDigest;
    value.text1 = {reinterpret_cast<std::uint8_t const*>(profile.data()), profile.size()};
    std::size_t text_bytes{};
    cugeo::geometry::cudf::detail::program_validation::validate_semantic(value, text_bytes);
    if (tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE) {
      value.arguments[1] = CUGEO_GEOMETRY_CUDF_SIDE_RIGHT;
      cugeo::geometry::cudf::detail::program_validation::validate_semantic(value, text_bytes);
    }
    for (std::string const& invalid : {std::string{}, std::string(64, '0'),
                                       std::string(64, 'a'), std::string(64, 'A'),
                                       std::string("profile")}) {
      value.text1 = {invalid.empty() ? nullptr : reinterpret_cast<std::uint8_t const*>(invalid.data()), invalid.size()};
      rejected(value);
    }
    value.text1 = {reinterpret_cast<std::uint8_t const*>(profile.data()), profile.size()};
    value.arguments[2] = 1;
    rejected(value);
  }
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND, CUGEO_GEOMETRY_CUDF_REQUIREMENT_SUBJECT);
    value.arguments[0] = 4;
    value.arguments[1] = 1;
    rejected(value);
  }
  rejected(record(CUGEO_GEOMETRY_CUDF_RECORD_RESULT, CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT));
  {
    auto value = record(CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION, CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE);
    value.arguments[0] = 1;
    rejected(value);
  }
}

void record_and_topology_contracts() {
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.stages[0].struct_size -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.stages[0].struct_size += 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.stages[0].demand_count = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.stages[1].input_offset = 0;
    fixture.stage_inputs[0] = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.boundaries[1].semantic_offset -= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.operations[0].operation_kind = 0xffffu;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.operations[0].nullable = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    // Scalar boundaries never carry relation fields.  This mutation used to
    // index an empty capability-output span with boundary field zero.
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    cugeo_geometry_cudf_program_field field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_field);
    field.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    field.type_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 0);
    fixture.boundaries[0].domain_kind = CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR;
    fixture.boundaries[0].field_count = 1;
    fixture.descriptor.field_count = 1;
    fixture.descriptor.fields = &field;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.semantics[0].kind = 0xffffu;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.semantics[2].arguments[0] = CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.descriptor.canonical_plan_digest = {};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    assert(validate_descriptor(cugeo::geometry::cudf::test::digest(0xee), fixture.descriptor) ==
           CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);
  }
}

void semantic_payload_contracts() {
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.operations[0].type_digest = cugeo::geometry::cudf::test::digest(0x90);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].type_digest = cugeo::geometry::cudf::test::digest(0x91);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[0].nullable = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[2].decimal_precision = 1;
    fixture.operations[2].type_digest = {};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    std::string oversized(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES + 1, 'r');
    fixture.operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_READ;
    fixture.operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
    fixture.operations[0].semantic_name = cugeo::geometry::cudf::test::bytes(oversized.data(), oversized.size());
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    constexpr char name[] = "core:and";
    constexpr char detail[] = "boolean";
    fixture.operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    fixture.operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    fixture.operations[0].semantic_name = cugeo::geometry::cudf::test::bytes(name, sizeof(name) - 1);
    fixture.operations[0].semantic_detail = cugeo::geometry::cudf::test::bytes(detail, sizeof(detail) - 1);
    fixture.operations[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    fixture.operations[0].type_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 0);
    fixture.operations[0].input0 = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    fixture.operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
    fixture.operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    fixture.operations[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    fixture.operations[0].type_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0);
    fixture.operations[0].value_valid = 1;
    fixture.operations[0].value_bits = 0x80000000ull;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[2].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[2].nullable = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    std::string oversized(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES + 1, 'p');
    fixture.operations[2].semantic_name =
        cugeo::geometry::cudf::test::bytes(oversized.data(), oversized.size());
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    fixture.operations[3].input0 = 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    auto& literal = fixture.operations[2];
    literal.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
    literal.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    literal.semantic_name = {};
    literal.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    literal.nullable = 0;
    literal.value_valid = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    auto& literal = fixture.operations[2];
    literal.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
    literal.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    literal.semantic_name = {};
    literal.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    literal.type_digest =
        cugeo::geometry::cudf::test::fixture_type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 0);
    literal.value_valid = 1;
    literal.value_bits = 2;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
}

void text_contracts() {
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    std::uint8_t nonnull_empty = 0;
    fixture.semantics[0].text0 = {&nonnull_empty, 0};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::UnitProgramFixture fixture;
    std::array<std::uint8_t, 1> malformed{{0xff}};
    fixture.operations[0].semantic_name = {malformed.data(), malformed.size()};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }

  cugeo::geometry::cudf::test::UnitProgramFixture fixture;
  constexpr std::size_t record_count =
      CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES / (CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES + 64) + 1;
  std::vector<cugeo_geometry_cudf_semantic_record> records(record_count);
  std::vector<std::uint8_t> first(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, 'a');
  auto const second = cugeo::geometry::cudf::detail::kSemanticProfileDigest;
  for (auto& record : records) {
    record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record);
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT;
    record.tag = CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION;
    record.arguments[2] = 0;
    record.arguments[3] = CUGEO_GEOMETRY_CUDF_GUARD_ALWAYS;
    record.arguments[4] = CUGEO_GEOMETRY_CUDF_ERROR_DESCRIPTOR_BINDING;
    record.text0 = {first.data(), first.size()};
    record.text1 = {reinterpret_cast<std::uint8_t const*>(second.data()), second.size()};
  }
  fixture.descriptor.semantic_count = records.size();
  fixture.descriptor.semantics = records.data();
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
}

void record_errors_precede_authority_errors() {
  cugeo::geometry::cudf::test::UnitProgramFixture fixture;

  // Make the caller authority claim invalid. A malformed record must still
  // produce its own stable status because record validation is the first phase.
  fixture.descriptor.required_backend_digest.bytes[0] ^= 0xff;
  fixture.descriptor.struct_size -= 1;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  fixture.descriptor.struct_size = sizeof(cugeo_geometry_cudf_program_desc);
  fixture.stages[0].stage_id = 1;
  assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
}

void equality_reference_and_type_contracts() {
  using cugeo::geometry::cudf::test::EqualityOperandForm;
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 1, 0};
    // Float equality remains semantically valid but is outside the bounded
    // native equality dispatch slice.
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1, 0, EqualityOperandForm::field, false, false, 0};
    // Scalar validation and dispatch share the exact strict nullability-OR
    // contract; a non-null Boolean output cannot hide a nullable operand.
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0, 0, EqualityOperandForm::parameter};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0, 0, EqualityOperandForm::field, false, false,
      UINT32_MAX, 0, false, true};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture;
    fixture.references[fixture.operations[3].reference_offset].kind =
      CUGEO_GEOMETRY_CUDF_REF_FIELD;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture;
    auto const call_records = fixture.operations[3].semantic_offset;
    auto& input = fixture.semantics[call_records + 2];
    input.arguments[1] = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    input.text0 = cugeo::geometry::cudf::test::fixture_type_digest_text(
        CUGEO_GEOMETRY_CUDF_TYPE_INT64, static_cast<std::uint32_t>(input.arguments[2]));
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture;
    constexpr char geometry[] = "geometry_geometry";
    fixture.operations[3].semantic_detail =
      cugeo::geometry::cudf::test::bytes(geometry, sizeof(geometry) - 1);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
}

void to_int64_call_contracts() {
  using cugeo::geometry::cudf::test::EqualityOperandForm;
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  for (auto const rejected_type :
       {CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64}) {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    // Keep the read/field/call dependency type-consistent so the ToInt64
    // operand check, rather than an incidental boundary mismatch, rejects it.
    fixture.fields[0].logical_type = rejected_type;
    fixture.fields[1].logical_type = rejected_type;
    fixture.fields[0].type_digest = cugeo::geometry::cudf::test::fixture_type_digest(
        rejected_type, fixture.fields[0].nullable);
    fixture.fields[1].type_digest = cugeo::geometry::cudf::test::fixture_type_digest(
        rejected_type, fixture.fields[1].nullable);
    for (auto& operation : fixture.operations) {
      if (operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32) {
        operation.logical_type = rejected_type;
        operation.type_digest = cugeo::geometry::cudf::test::fixture_type_digest(
            rejected_type, operation.nullable);
      }
    }
    for (auto& record : fixture.semantics) {
      if ((record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT ||
           record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) &&
          record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_INT32) {
        record.arguments[1] = rejected_type;
        record.text0 = cugeo::geometry::cudf::test::fixture_type_digest_text(
            rejected_type, static_cast<std::uint32_t>(record.arguments[2]));
      }
    }
    auto const rejected = validate(fixture);
    assert(rejected == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH ||
           rejected == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }

  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    constexpr char old_detail[] = "int32_to_int64";
    fixture.operations[2].semantic_detail = cugeo::geometry::cudf::test::bytes(
      old_detail, sizeof(old_detail) - 1);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    constexpr char versioned_detail[] = "integer_to_int64_v1";
    fixture.operations[2].semantic_detail = cugeo::geometry::cudf::test::bytes(
      versioned_detail, sizeof(versioned_detail) - 1);
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    --fixture.operations[2].struct_size;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    fixture.descriptor.contract_digest[0] ^= 1;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }

  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    fixture.references[fixture.operations[2].reference_offset].kind =
      CUGEO_GEOMETRY_CUDF_REF_FIELD;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  {
    cugeo::geometry::cudf::test::EqualityProjectionProgramFixture fixture{
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0, EqualityOperandForm::to_int64};
    fixture.operations[2].reference_count = 0;
    assert(validate(fixture) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
}

// Parity with Rust c_abi.rs validate_call_value_types (L4a c9d0956): an
// in_list whose overload names no value family is rejected, never read as
// Duration (the old native fallback) or as a geometry call.
void unknown_comparison_overload_is_rejected() {
  auto record = [](std::uint64_t type) {
    cugeo_geometry_cudf_semantic_record value{};
    value.arguments[1] = type;
    value.arguments[2] = 0;
    return value;
  };
  auto call = [](std::string_view name, std::string_view detail) {
    cugeo_geometry_cudf_program_operation operation{};
    operation.operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operation.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    operation.nullable = 0;
    operation.semantic_name = cugeo::geometry::cudf::test::bytes(name.data(), name.size());
    operation.semantic_detail = cugeo::geometry::cudf::test::bytes(detail.data(), detail.size());
    return operation;
  };
  using cugeo::geometry::cudf::detail::program_call_value_types_valid;
  std::array const durations{record(CUGEO_GEOMETRY_CUDF_TYPE_DURATION), record(CUGEO_GEOMETRY_CUDF_TYPE_DURATION)};
  std::array const geometries{record(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY), record(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)};
  for (std::string_view overload : {"interval", "", "geometry_geometry", "bogus"}) {
    assert(!program_call_value_types_valid(call("core:in_list", overload), durations));
    assert(!program_call_value_types_valid(call("core:in_list", overload), geometries));
  }
  assert(program_call_value_types_valid(call("core:in_list", "duration"), durations));
  std::array const three{record(CUGEO_GEOMETRY_CUDF_TYPE_DURATION), record(CUGEO_GEOMETRY_CUDF_TYPE_DURATION),
                         record(CUGEO_GEOMETRY_CUDF_TYPE_DURATION)};
  assert(program_call_value_types_valid(call("core:in_list", "duration"), three));
  // The typed branch still admits its named families and nothing else.
  assert(program_call_value_types_valid(call("core:equal", "duration"), durations));
  assert(!program_call_value_types_valid(call("core:equal", "timestamp"), durations));
  assert(!program_call_value_types_valid(call("core:add", "duration"), durations));
  // Non-list calls keep their own overload rows.
  assert(program_call_value_types_valid(call("spatial:intersects", "geometry_geometry"),
                                        geometries));
}

// core:case_when detail searched_geometry: a Boolean condition and two
// Geometry arms; the Geometry result is nullable exactly when either arm is
// (the Rust mirror is validate_call_value_types). A built program of that
// shape validates.
void searched_geometry_call_contracts() {
  auto record = [](std::uint64_t type, bool nullable) {
    cugeo_geometry_cudf_semantic_record value{};
    value.arguments[1] = type;
    value.arguments[2] = nullable ? 1 : 0;
    return value;
  };
  auto call = [](std::uint32_t type, bool nullable,
                 std::string_view detail = "searched_geometry") {
    cugeo_geometry_cudf_program_operation operation{};
    operation.operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operation.logical_type = type;
    operation.nullable = nullable ? 1 : 0;
    constexpr std::string_view name = "core:case_when";
    operation.semantic_name = cugeo::geometry::cudf::test::bytes(name.data(), name.size());
    operation.semantic_detail = cugeo::geometry::cudf::test::bytes(detail.data(), detail.size());
    return operation;
  };
  using cugeo::geometry::cudf::detail::program_call_value_types_valid;
  auto const condition = record(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, true);
  auto const nullable = record(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true);
  auto const required = record(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false);
  std::array const then_nullable{condition, nullable, required};
  std::array const else_nullable{condition, required, nullable};
  std::array const both_required{condition, required, required};
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true), then_nullable));
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true), else_nullable));
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false), both_required));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false), then_nullable));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true), both_required));
  std::array const integer_arm{condition, required, record(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false)};
  std::array const geometry_condition{required, required, required};
  std::array const two{condition, required};
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false), integer_arm));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false), geometry_condition));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false), two));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false), both_required));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false, "searched_value"),
                                         both_required));

  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  sb::StageProgramBuilder builder;
  auto const backend = cugeo::geometry::cudf::test::digest(0x22);
  builder.set_backend_digest(backend);
  auto const read = builder.read("input", "rows", {
      {1, "id", sb::int64(false)},
      {2, "g", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, 0)}});
  builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const taken = sb::compare(builder, "core:less_than", "int64",
                                 {builder.field_in(read, 1),
                                  builder.literal(sb::int64(false), true, 3)});
  auto const selected = builder.call(
      "core:case_when", "searched_geometry",
      {taken, builder.field_in(read, 2), builder.literal_geometry("POLYGON ((0 0, 1 0, 1 1, 0 0))")},
      sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true));
  builder.result(builder.project(read, {selected},
                                 {{3, "g", builder.occurrence_type(selected)}}));
  assert(validate_descriptor(backend, builder.finish()) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

// core:coalesce: two or more operands of the result's one value type (scale
// included), NULL only where every operand is; each detail names its family
// (the Rust mirror is validate_call_value_types). Built programs of any width
// validate; one operand does not.
void coalesce_call_contracts() {
  auto record = [](std::uint64_t type, bool nullable, std::uint64_t scale = 0) {
    cugeo_geometry_cudf_semantic_record value{};
    value.arguments[1] = type;
    value.arguments[2] = nullable ? 1 : 0;
    value.arguments[5] = type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ? 12 : 0;
    value.arguments[6] = scale;
    return value;
  };
  auto call = [](std::uint32_t type, bool nullable, std::string_view detail,
                 std::string_view name = "core:coalesce") {
    cugeo_geometry_cudf_program_operation operation{};
    operation.operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    operation.logical_type = type;
    operation.nullable = nullable ? 1 : 0;
    if (type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
      operation.decimal_precision = 12;
      operation.decimal_scale = 2;
    }
    operation.semantic_name = cugeo::geometry::cudf::test::bytes(name.data(), name.size());
    operation.semantic_detail = cugeo::geometry::cudf::test::bytes(detail.data(), detail.size());
    return operation;
  };
  using cugeo::geometry::cudf::detail::program_call_value_types_valid;
  std::vector<cugeo_geometry_cudf_semantic_record> wide(1000, record(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true));
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true, "coalesce_value"), wide));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false, "coalesce_value"), wide));
  wide.back() = record(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false);
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false, "coalesce_value"), wide));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true, "coalesce_value"), wide));
  std::array const mixed{record(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true), record(CUGEO_GEOMETRY_CUDF_TYPE_INT32, true)};
  std::array const scale{record(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 2), record(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 2)};
  std::array const rescaled{record(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 2),
                            record(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 3)};
  std::array const floats{record(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true), record(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true)};
  std::array const geometries{record(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true),
                              record(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false)};
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true, "coalesce_value"), mixed));
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, "coalesce_value"), scale));
  assert(
      !program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, "coalesce_value"), rescaled));
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true, "coalesce_float64"),
                                        floats));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true, "coalesce_value"),
                                         floats));
  assert(program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false, "coalesce_geometry"),
                                        geometries));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true, "coalesce_geometry"),
                                         geometries));
  assert(!program_call_value_types_valid(call(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false, "coalesce_value"),
                                         geometries));
  assert(!program_call_value_types_valid(
      call(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true, "coalesce_value", "core:case_when"), mixed));

  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  auto const backend = cugeo::geometry::cudf::test::digest(0x23);
  auto program = [&](std::size_t width) {
    sb::StageProgramBuilder builder;
    builder.set_backend_digest(backend);
    std::vector<sb::FieldSpec> fields;
    for (std::size_t i = 0; i < width; ++i) {
      fields.push_back({static_cast<std::uint32_t>(i + 1), "c" + std::to_string(i),
                        sb::int64(true)});
    }
    auto const read = builder.read("input", "rows", fields);
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> operands;
    for (std::size_t i = 0; i < width; ++i) {
      operands.push_back(builder.field_in(read, static_cast<std::uint32_t>(i + 1)));
    }
    auto const value = builder.call("core:coalesce", "coalesce_value", operands, sb::int64(true));
    builder.result(
        builder.project(read, {value},
                        {{static_cast<std::uint32_t>(width + 1), "v",
                          builder.occurrence_type(value)}}));
    return validate_descriptor(backend, builder.finish());
  };
  for (std::size_t const width : {std::size_t{2}, std::size_t{128}, std::size_t{1000}}) {
    assert(program(width) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  assert(program(1) != CUGEO_GEOMETRY_CUDF_SUCCESS);
}
}

namespace {

namespace sb = cugeo::geometry::cudf::test::stage_builder;

// READ -> FILTER(0 < id) -> PROJECT(vendor, 0 < id) -> AGGREGATE(vendor;
// COUNT(*)) -> PROJECT -> TOP_K -> RESULT, one stage each; `materialized`
// marks the first PROJECT CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED.
void build_demand_chain(sb::StageProgramBuilder& b, bool materialized) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kVendor}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const kept = b.filter(read, sb::compare(b, "core:less_than", "int64",
      {b.literal(sb::int64(false), true, 0), b.field_in(read, sb::trip::kId)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  if (materialized) b.materialize();
  auto const positive = sb::compare(b, "core:less_than", "int64",
      {b.literal(sb::int64(false), true, 0), b.field_in(kept, sb::trip::kId)});
  auto const projected = b.project(kept, {b.field_in(kept, sb::trip::kVendor), positive},
      {{60, "vendor", sb::text(true)}, {61, "positive", b.occurrence_type(positive)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const grouped = b.aggregate(projected, {b.field_in(projected, 60)},
      {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
      {{70, "vendor", sb::text(true)}, {71, "n", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const named = b.project(grouped, {b.field_in(grouped, 70), b.field_in(grouped, 71)},
      {{80, "vendor", sb::text(true)}, {81, "n", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(named, {{b.field_in(named, 81), true, false}}, 3));
}

// The operation index of the `ordinal`-th operation of kind `kind` in stage
// `stage`.
std::uint64_t operation_of(sb::StageProgramBuilder& b, std::uint32_t stage, std::uint32_t kind,
                           std::size_t ordinal = 0) {
  auto const operations = b.operations();
  for (std::size_t i = 0; i < operations.size(); ++i) {
    if (operations[i].stage_id == stage && operations[i].operation_kind == kind &&
        ordinal-- == 0) {
      return i;
    }
  }
  throw std::logic_error("no such operation");
}

cugeo_geometry_cudf_stage_demand demand(cugeo_geometry_cudf_demand_kind kind, std::uint64_t producer, std::uint64_t consumer) {
  auto term = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_stage_demand);
  term.kind = kind;
  term.producer = producer;
  term.consumer = consumer;
  return term;
}

// Validates `b`'s program with `terms` as (stage, term) pairs, in stage
// order; returns the status and the refusal's message.
std::pair<cugeo_geometry_cudf_status, std::string> validate_with(
    sb::StageProgramBuilder& b, std::vector<std::pair<std::size_t, cugeo_geometry_cudf_stage_demand>> const& terms) {
  std::vector<cugeo_geometry_cudf_stage_demand> records;
  auto stages = b.stages();
  for (std::size_t stage = 0; stage < stages.size(); ++stage) {
    stages[stage].demand_offset = records.size();
    for (auto const& [owner, term] : terms) {
      if (owner == stage) records.push_back(term);
    }
    stages[stage].demand_count = records.size() - stages[stage].demand_offset;
  }
  auto& descriptor = b.mutable_descriptor();
  descriptor.demand_count = records.size();
  descriptor.demands = records.empty() ? nullptr : records.data();
  try {
    (void)cugeo::geometry::cudf::detail::validate_program_records(descriptor, std::pmr::get_default_resource());
    return {CUGEO_GEOMETRY_CUDF_SUCCESS, {}};
  } catch (StatusError const& error) {
    return {error.status(), error.what()};
  }
}

void demand_term_contracts() {
  sb::StageProgramBuilder b;
  build_demand_chain(b, false);
  auto const read = operation_of(b, 0, CUGEO_GEOMETRY_CUDF_OP_READ);
  auto const filter = operation_of(b, 1, CUGEO_GEOMETRY_CUDF_OP_FILTER);
  auto const filtered = operation_of(b, 1, CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL);
  auto const project = operation_of(b, 2, CUGEO_GEOMETRY_CUDF_OP_PROJECT);
  auto const projected = operation_of(b, 2, CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL);
  auto const aggregate = operation_of(b, 3, CUGEO_GEOMETRY_CUDF_OP_AGGREGATE);
  auto const named = operation_of(b, 4, CUGEO_GEOMETRY_CUDF_OP_PROJECT);
  auto const top_k = operation_of(b, 5, CUGEO_GEOMETRY_CUDF_OP_TOP_K);
  auto const refused = [&](std::vector<std::pair<std::size_t, cugeo_geometry_cudf_stage_demand>> const& terms,
                           std::string_view reason) {
    auto const [status, message] = validate_with(b, terms);
    assert(status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(message.find(reason) != std::string::npos);
  };
  // Every row of the propagation table that passes.
  auto const bound = std::vector<std::pair<std::size_t, cugeo_geometry_cudf_stage_demand>>{
      {1, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregate)},
      {1, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, filter, top_k)},
      {1, demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, filtered, projected)},
      {2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, project, aggregate)},
      {2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, project, top_k)},
      {3, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, aggregate, top_k)},
      {4, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, named, top_k)}};
  assert(validate_with(b, bound).first == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(validate_with(b, {}).first == CUGEO_GEOMETRY_CUDF_SUCCESS);

  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, filtered, projected)}}, "producer outside its stage");
  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregate)}}, "producer outside its stage");
  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, projected, aggregate)}}, "relational operation");
  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, projected, filtered)}}, "not in a later stage");
  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, project, top_k)}}, "consumer kind");
  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, project, aggregate)}}, "consumer kind");
  refused({{1, demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, filtered, named)}}, "consumer kind");
  // FILTER stops REDUCE and BOUND; AGGREGATE stops BOUND without REDUCE.
  refused({{0, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, read, aggregate)}}, "stopping operator");
  refused({{0, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, read, top_k)}}, "stopping operator");
  refused({{1, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, filter, top_k)}}, "stopping operator");
  refused({{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, project, top_k)},
           {3, demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, aggregate, top_k)}},
          "stopping operator");

  // Record fields, before any binding.
  for (auto kind : {cugeo_geometry_cudf_demand_kind{0}, cugeo_geometry_cudf_demand_kind{CUGEO_GEOMETRY_CUDF_DEMAND_VALUE + 1}}) {
    assert(validate_with(b, {{2, demand(kind, project, aggregate)}}).first == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  auto const count = b.operations().size();
  assert(validate_with(b, {{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, count, aggregate)}}).first ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(validate_with(b, {{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, project, count)}}).first ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  {
    auto term = demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, project, aggregate);
    term.struct_size += 1;
    assert(validate_with(b, {{2, term}}).first == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    term = demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, project, aggregate);
    term.reserved[1] = 1;
    assert(validate_with(b, {{2, term}}).first == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  // The stage partition of the demand array.
  assert(validate_with(b, {{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, project, aggregate)}}).first == CUGEO_GEOMETRY_CUDF_SUCCESS);
  b.stages()[3].demand_offset = 0;
  try {
    (void)cugeo::geometry::cudf::detail::validate_program_records(b.finish(), std::pmr::get_default_resource());
    assert(false);
  } catch (StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  }
  b.mutable_descriptor().demands = nullptr;
  b.stages()[3].demand_offset = 1;
  assert(validate_descriptor(b.finish().required_backend_digest, b.finish()) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);

  // A materialized relation stops every kind.
  {
    sb::StageProgramBuilder materialized;
    build_demand_chain(materialized, true);
    auto const [status, message] = validate_with(materialized,
        {{2, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, operation_of(materialized, 2, CUGEO_GEOMETRY_CUDF_OP_PROJECT),
                    operation_of(materialized, 3, CUGEO_GEOMETRY_CUDF_OP_AGGREGATE))}});
    assert(status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && message.find("materialized") != std::string::npos);
  }
  // A relation with more than one consumer stops every kind: the Read feeds
  // an AGGREGATE and a TOP_K.
  {
    namespace sq = cugeo::geometry::cudf::test::scalar_qualification;
    sb::StageProgramBuilder shared;
    auto const rows = shared.read(sq::kInput, sq::kDomain, sq::fields());
    shared.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const count_rows = shared.aggregate(rows, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                             {{1510, "n", sb::int64(false)}});
    shared.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const scalar = shared.scalarize(count_rows, {1511, "scalar", sb::int64(false)});
    shared.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    auto const first = shared.top_k(rows, {{shared.field_in(rows, sq::kId), false, false}}, 1);
    shared.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    shared.result(shared.constant_join(first, scalar));
    auto const [status, message] = validate_with(shared,
        {{0, demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, operation_of(shared, 0, CUGEO_GEOMETRY_CUDF_OP_READ),
                    operation_of(shared, 1, CUGEO_GEOMETRY_CUDF_OP_AGGREGATE))}});
    assert(status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
           message.find("more than one consumer") != std::string::npos);
  }
}

}  // namespace

int main() {
  unit_record_contracts();
  geometry_input_record_contracts();
  ordinate_geometry_contracts();
  unknown_comparison_overload_is_rejected();
  searched_geometry_call_contracts();
  coalesce_call_contracts();
  rich_baseline_contracts();
  aggregate_count_contracts();
  aggregate_collect_geometry_contracts();
  aggregate_float8_average_contracts();
  knn_descriptor_contracts();
  exact_type_digest_is_bound_to_program_metadata();
  read_binding_record_contracts();
  every_record_header_and_reserved_family();
  rich_partition_topology_and_result_families();
  semantic_record_payload_families();
  descriptor_and_pointer_contracts();
  record_and_topology_contracts();
  semantic_payload_contracts();
  text_contracts();
  record_errors_precede_authority_errors();
  equality_reference_and_type_contracts();
  to_int64_call_contracts();
  stage_route_partition_contracts();
  demand_term_contracts();
}
