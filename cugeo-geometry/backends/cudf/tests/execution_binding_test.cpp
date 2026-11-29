// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "execution_binding_fixtures.hpp"

using namespace cugeo::geometry::cudf::test::execution_binding;

namespace {

void success_and_reordering() {
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  std::swap(inputs[0], inputs[1]);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto program_refs = owned.program->reference_count_for_test();
  auto table0_refs = owned.tables[0]->reference_count_for_test();
  {
    auto binding = cugeo::geometry::cudf::test::bind_test_tables(
        owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
        kOps);
    assert(binding->inputs().size() == 2);
    assert(binding->inputs()[0].table == owned.tables[0]);
    assert(binding->inputs()[1].table == owned.tables[1]);
    assert(binding->reads().size() == 2);
    assert(binding->fields_for_read(0).size() == 1);
    assert(binding->fields_for_read(0)[0].kind == BoundFieldKind::ordinary);
    assert(binding->fields_for_read(0)[0].table_field_id == 10);
    assert(binding->fields_for_read(0)[0].output_field_id == 20);
    assert(owned.program->reference_count_for_test() == program_refs + 1);
    assert(owned.tables[0]->reference_count_for_test() == table0_refs + 1);
  }
  assert(owned.program->reference_count_for_test() == program_refs);
  assert(owned.tables[0]->reference_count_for_test() == table0_refs);
}

void inventory_and_precedence() {
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);

  descriptor.expected_program_identity = {1, 1};
  inputs[0].struct_size = 0;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_STALE_DATA);
  descriptor.expected_program_identity = owned.program->info().program_identity;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  inputs[0] = execution_inputs(owned)[0];

  // Reserved words are rejected without interpreting their contents as pointers.
  auto bind = [&] { return cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(), kOps); };
  for (auto& word : inputs[0].reserved) {
    word = 1;
    assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
    word = 0;
  }
  inputs[0].geometry_occurrences = reinterpret_cast<cugeo_geometry_cudf_geometry_occurrences const*>(1);
  inputs[0].struct_size = offsetof(cugeo_geometry_cudf_execution_input, geometry_occurrences);
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  inputs[0] = execution_inputs(owned)[0];

  auto one = std::span<cugeo_geometry_cudf_execution_input const>(inputs.data(), 1);
  auto missing = execute_desc(*owned.program, one);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, missing,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

  // Two inputs of one Read.
  inputs[1].read_id = inputs[0].read_id;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);

  // An input of a Read the program does not have, in place of one it has.
  inputs = execution_inputs(owned);
  descriptor.inputs = inputs.data();
  inputs[1].read_id = 999;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

  // An input whose source is not its Read's.
  inputs = execution_inputs(owned);
  descriptor.inputs = inputs.data();
  static constexpr std::string_view unexpected = "z";
  inputs[1].input_id = bytes(unexpected);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

  // Read b's table under Read a's ID and the reverse: each input names
  // another Read's source.
  inputs = execution_inputs(owned);
  descriptor.inputs = inputs.data();
  std::swap(inputs[0].read_id, inputs[1].read_id);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

  inputs = execution_inputs(owned);
  inputs.push_back(inputs.back());
  inputs.back().read_id = 999;
  auto extra = execute_desc(*owned.program, inputs);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, extra,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  inputs.back().struct_size = 0;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, extra,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
}

void context_failures() {
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  cugeo_geometry_cudf_digest256 backend{};
  backend.bytes[0] = 3;
  auto* other = cugeo::geometry::cudf::detail::create_test_context(
      backend, std::pmr::get_default_resource());
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    other, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);

  auto metadata = table_metadata(std::pmr::get_default_resource(), "a", 10);
  auto* foreign = cugeo::geometry::cudf::detail::copy_table(
      other, metadata, std::pmr::get_default_resource(), new FakeNativeState,
      destroy_dummy);
  inputs[0].table = foreign;
  inputs[0].table_owner = metadata.table_owner;
  inputs[0].table_version = metadata.table_version;
  descriptor.inputs = inputs.data();
  auto const refs = foreign->reference_count_for_test();
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  assert(foreign->reference_count_for_test() == refs);
  cugeo::geometry::cudf::detail::release_table(foreign);
  other->release();
}

void canonical_input_error_precedence() {
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  std::reverse(inputs.begin(), inputs.end());
  auto descriptor = execute_desc(*owned.program, inputs);
  auto& first = const_cast<TablePreflight&>(owned.tables[0]->metadata());
  auto& second = const_cast<TablePreflight&>(owned.tables[1]->metadata());
  first.field_index.clear();
  second.row_domain_name = second.input_id;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
}

void table_and_field_failures() {
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);

  inputs[0].table_version.lo += 1;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_STALE_DATA);
  inputs = execution_inputs(owned);
  descriptor.inputs = inputs.data();

  auto& metadata = const_cast<TablePreflight&>(owned.tables[0]->metadata());
  auto saved_domain = metadata.row_domain_name;
  metadata.row_domain_name = metadata.input_id;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  metadata.row_domain_name = saved_domain;

  auto saved_input = metadata.input_id;
  metadata.input_id = metadata.row_domain_name;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  metadata.input_id = saved_input;

  auto saved_name = metadata.columns[0].field_name;
  metadata.columns[0].field_name = metadata.input_id;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  metadata.columns[0].field_name = saved_name;

  auto saved_index = metadata.field_index;
  metadata.field_index.clear();
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  metadata.field_index = saved_index;

  auto& column = metadata.columns[0];
  auto saved_type = column.logical_type;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  column.logical_type = saved_type;
  column.nullable = true;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  column.nullable = false;

  BindingNativeOps bad{kOps};
  bad.ordinary_coherent = [](void const*, std::size_t,
                             ColumnPreflight const&) noexcept { return false; };
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), bad); }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);

  // Unused extra fields are legal.
  metadata.columns.push_back(column);
  metadata.columns.back().field_id = 999;
  metadata.field_index.emplace(999,
                               cugeo::geometry::cudf::detail::TableFieldIndexEntry{false, 1});
  auto binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
      kOps);
  assert(binding->inputs().size() == 2);
}

void allocation_rollback() {
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto const program_refs = owned.program->reference_count_for_test();
  std::array<std::uint64_t, 2> table_refs{
      owned.tables[0]->reference_count_for_test(),
      owned.tables[1]->reference_count_for_test()};
  bool reached_success = false;
  std::size_t refused_runs = 0;
  for (std::size_t fail_at = 0; fail_at < 64; ++fail_at) {
    FailingResource resource(fail_at);
    auto result = status([&] {
      auto binding = cugeo::geometry::cudf::test::bind_test_tables(
          owned.context, owned.program, descriptor, &resource, kOps);
    });
    assert(result == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || result == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert((result == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) == (resource.refusals() != 0));
    refused_runs += resource.refusals() != 0;
    assert(owned.program->reference_count_for_test() == program_refs);
    assert(owned.tables[0]->reference_count_for_test() == table_refs[0]);
    assert(owned.tables[1]->reference_count_for_test() == table_refs[1]);
    if (result == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      reached_success = true;
      break;
    }
  }
  assert(reached_success && refused_runs != 0);
}

void repeated_reads_and_empty_relations() {
  ProgramFixture repeated(true);
  // The later Read reads the same source field under a distinct output ID.
  repeated.semantics[7].arguments[1] = 10;
  auto owned = handles(repeated);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
      kOps);
  // Two Reads of one source: one input each, under one source identity.
  assert(binding->inputs().size() == 2);
  assert(binding->reads().size() == 2);
  assert(binding->reads()[0].relation_id == 100 && binding->reads()[1].relation_id == 101);
  assert(binding->reads()[0].input_index == 0 && binding->reads()[1].input_index == 1);
  assert(binding->inputs()[0].table == owned.tables[0]);
  assert(binding->inputs()[1].table == owned.tables[1]);
  assert(binding->fields_for_read(0)[0].table_field_id == 10);
  assert(binding->fields_for_read(1)[0].table_field_id == 10);
  assert(binding->fields_for_read(0)[0].output_field_id == 20);
  assert(binding->fields_for_read(1)[0].output_field_id == 21);

  // Each Read binds a table holding only its own fields: Read 100 reads
  // source fields 10 and 11, Read 101 field 10 alone.
  ProgramFixture subset;
  subset.make_multifield_subset();
  auto subset_owned = handles(subset);
  auto subset_inputs = execution_inputs(subset_owned);
  std::reverse(subset_inputs.begin(), subset_inputs.end());
  auto subset_desc = execute_desc(*subset_owned.program, subset_inputs);
  auto subset_binding = cugeo::geometry::cudf::test::bind_test_tables(
      subset_owned.context, subset_owned.program, subset_desc,
      std::pmr::get_default_resource(), kOps);
  assert(subset_binding->inputs().size() == 2);
  assert(subset_binding->inputs()[0].table == subset_owned.tables[0]);
  assert(subset_binding->inputs()[1].table == subset_owned.tables[1]);
  assert(subset_owned.tables[0]->metadata().columns.size() == 2);
  assert(subset_owned.tables[1]->metadata().columns.size() == 1);
  assert(subset_binding->fields_for_read(0).size() == 2);
  assert(subset_binding->fields_for_read(0)[0].table_field_ordinal == 0);
  assert(subset_binding->fields_for_read(0)[1].table_field_ordinal == 1);
  assert(subset_binding->fields_for_read(1).size() == 1);
  assert(subset_binding->fields_for_read(1)[0].table_field_ordinal == 0);
  assert(subset_binding->fields_for_read(1)[0].output_field_id == 30);

  // Shared: both Reads bind the wider table, each only its own fields.
  auto shared_inputs = subset_inputs;
  for (auto& input : shared_inputs) {
    if (input.read_id == 101) {
      input.table = subset_owned.tables[0];
      input.table_version = subset_owned.tables[0]->metadata().table_version;
      input.table_owner = subset_owned.tables[0]->metadata().table_owner;
    }
  }
  auto shared_desc = execute_desc(*subset_owned.program, shared_inputs);
  auto shared_binding = cugeo::geometry::cudf::test::bind_test_tables(
      subset_owned.context, subset_owned.program, shared_desc,
      std::pmr::get_default_resource(), kOps);
  assert(shared_binding->inputs().size() == 2);
  assert(shared_binding->inputs()[0].table == subset_owned.tables[0]);
  assert(shared_binding->inputs()[1].table == subset_owned.tables[0]);
  assert(shared_binding->inputs()[0].read_id == 100 &&
         shared_binding->inputs()[1].read_id == 101);
  assert(shared_binding->fields_for_read(0).size() == 2);
  assert(shared_binding->fields_for_read(1).size() == 1);
  assert(shared_binding->fields_for_read(1)[0].table_field_id == 10);
  assert(shared_binding->fields_for_read(1)[0].output_field_id == 30);

  // Misbound: each table under the other Read's ID. The narrower table
  // lacks field 11 that Read 100 reads.
  std::swap(subset_inputs[0].read_id, subset_inputs[1].read_id);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    subset_owned.context, subset_owned.program, subset_desc,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  // Collapsed: one table for both Reads of the source binds no input of
  // the second Read.
  subset_inputs = execution_inputs(subset_owned);
  auto collapsed = execute_desc(
      *subset_owned.program, std::span<cugeo_geometry_cudf_execution_input const>(subset_inputs.data(), 1));
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    subset_owned.context, subset_owned.program, collapsed,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
  // Duplicate: both inputs name Read 100.
  subset_inputs[1].read_id = subset_inputs[0].read_id;
  auto duplicate = execute_desc(*subset_owned.program, subset_inputs);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    subset_owned.context, subset_owned.program, duplicate,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);

  ProgramFixture empty(false, true);
  auto empty_owned = handles(empty, true, 37);
  auto empty_inputs = execution_inputs(empty_owned);
  auto empty_desc = execute_desc(*empty_owned.program, empty_inputs);
  auto empty_binding = cugeo::geometry::cudf::test::bind_test_tables(
      empty_owned.context, empty_owned.program, empty_desc,
      std::pmr::get_default_resource(), kOps);
  assert(empty_binding->inputs()[0].rows == 37);
  assert(empty_binding->fields_for_read(0).empty());
}

void scalar_cardinality() {
  ProgramFixture scalar(false, false, CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR);
  auto wrong = handles(scalar, false, 2);
  auto inputs = execution_inputs(wrong);
  auto descriptor = execute_desc(*wrong.program, inputs);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    wrong.context, wrong.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
}

void type_authority_precedence() {
  ProgramFixture fixture;
  cugeo_geometry_cudf_digest256 unknown{};
  unknown.bytes[0] = 0xff;
  fixture.fields[0].type_digest = unknown;
  std::fill(std::begin(fixture.semantics[3].arguments) + 3,
            std::begin(fixture.semantics[3].arguments) + 7, 0);
  store_digest(fixture.semantics[3].arguments + 3, unknown);
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto& column = const_cast<TablePreflight&>(owned.tables[0]->metadata()).columns[0];
  column.type_digest = unknown;
  column.nullable = true;
  // A digest that is not the canonical digest of the declared tuple.
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);

  ProgramFixture wrong_layout;
  wrong_layout.fields[0].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
  auto layout_owned = handles(wrong_layout);
  auto layout_inputs = execution_inputs(layout_owned);
  auto layout_desc = execute_desc(*layout_owned.program, layout_inputs);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    layout_owned.context, layout_owned.program, layout_desc,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);

  auto expect_trusted_digest_swap_rejected = [&](auto const& swapped) {
    ProgramFixture swapped_fixture;
    std::memcpy(swapped_fixture.fields[0].type_digest.bytes,
                swapped.type_digest.data(), 32);
    std::fill(swapped_fixture.semantics[3].arguments + 3,
              swapped_fixture.semantics[3].arguments + 7, 0);
    store_digest(swapped_fixture.semantics[3].arguments + 3,
                 swapped_fixture.fields[0].type_digest);
    auto swapped_owned = handles(swapped_fixture);
    auto swapped_inputs = execution_inputs(swapped_owned);
    auto swapped_desc = execute_desc(*swapped_owned.program, swapped_inputs);
    assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                      swapped_owned.context, swapped_owned.program, swapped_desc,
                      std::pmr::get_default_resource(), kOps); }) ==
           CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  };
  expect_trusted_digest_swap_rejected(
      primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false));
  expect_trusted_digest_swap_rejected(
      primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_INT32, true));
}

// Decimal(12,2) and Timestamp(us) were not rows of the retired generated
// input-type table. They bind whenever descriptor and table agree on the
// canonical type; each native path checks the types it consumes.
void canonical_types_beyond_the_retired_table_bind() {
  auto bind_with = [](std::uint32_t logical_type, std::int32_t precision,
                      std::int32_t scale, std::uint32_t unit,
                      std::uint32_t adjusted) {
    ProgramFixture fixture;
    auto const digest = cugeo::geometry::cudf::detail::canonical_value_type_digest(
        logical_type, precision, scale, unit, adjusted, 0);
    assert(digest.has_value());
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(fixture.descriptor.field_count);
         ++index) {
      auto& field = fixture.fields[index];
      field.logical_type = logical_type;
      field.decimal_precision = precision;
      field.decimal_scale = scale;
      field.time_unit = unit;
      field.timestamp_adjusted_to_utc = adjusted;
      field.nullable = 0;
      field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      field.type_digest = *digest;
      auto& mapping = fixture.semantics[index * 4 + 3];
      std::fill(mapping.arguments + 3, mapping.arguments + 7, 0);
      store_digest(mapping.arguments + 3, field.type_digest);
    }
    auto owned = handles(fixture);
    auto inputs = execution_inputs(owned);
    auto descriptor = execute_desc(*owned.program, inputs);
    auto binding = cugeo::geometry::cudf::test::bind_test_tables(
        owned.context, owned.program, descriptor,
        std::pmr::get_default_resource(), kOps);
    assert(!binding->fields_for_read(0).empty());
    for (auto const& mapping : binding->fields_for_read(0)) {
      assert(mapping.kind == BoundFieldKind::ordinary);
    }
  };
  bind_with(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 12, 2, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE);
  bind_with(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
}

void exact_parameter_binding_is_fail_closed() {
  auto assert_authority_digest = [](std::uint32_t logical_type,
                                    std::int32_t decimal_precision,
                                    std::int32_t decimal_scale,
                                    std::uint32_t time_unit,
                                    std::uint32_t adjusted) {
    auto const canonical = cugeo::geometry::cudf::detail::canonical_value_type_digest(
        logical_type, decimal_precision, decimal_scale, time_unit, adjusted, 0);
    assert(canonical.has_value());
    auto const& authority = primitive_type(logical_type, false);
    assert(std::memcmp(canonical->bytes, authority.type_digest.data(), 32) == 0);
  };
  assert_authority_digest(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 15, 5,
                          CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE);
  assert_authority_digest(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0,
                          CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
                          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);

  auto expect_metadata_mutation_rejected = [](std::uint32_t logical_type,
                                              auto&& mutate) {
    ProgramFixture fixture;
    fixture.use_authority(primitive_type(logical_type, false));
    auto owned = handles(fixture);
    auto inputs = execution_inputs(owned);
    auto descriptor = execute_desc(*owned.program, inputs);
    auto binding = cugeo::geometry::cudf::test::bind_test_tables(
        owned.context, owned.program, descriptor,
        std::pmr::get_default_resource(), kOps);
    binding.reset();

    auto& column =
        const_cast<TablePreflight&>(owned.tables[0]->metadata()).columns[0];
    mutate(column);
    assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                      owned.context, owned.program, descriptor,
                      std::pmr::get_default_resource(), kOps); }) ==
           CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  };
  expect_metadata_mutation_rejected(
      CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
      [](ColumnPreflight& column) { column.decimal_scale = 2; });
  expect_metadata_mutation_rejected(
      CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
      [](ColumnPreflight& column) {
        column.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
      });

  ProgramFixture repeated(true);
  repeated.use_authority(primitive_type(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, false));
  repeated.semantics[7].arguments[1] = 10;
  repeated.fields[1].decimal_scale = 2;
  assert(status([&] { (void)handles(repeated); }) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
}
void wide_binding() {
  WideProgramFixture fixture(256);
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  std::reverse(inputs.begin(), inputs.end());
  auto descriptor = execute_desc(*owned.program, inputs);
  auto binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
      kOps);
  assert(binding->inputs().size() == 256);
  assert(binding->reads().size() == 256);
  assert(binding->inputs().front().table == owned.tables.front());
  assert(binding->inputs().back().table == owned.tables.back());
}

void child_process_rejected() {
#if !defined(_WIN32)
  ProgramFixture fixture;
  auto owned = handles(fixture);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto child = ::fork();
  assert(child >= 0);
  if (child == 0) {
    auto result = status([&] {
      (void)cugeo::geometry::cudf::test::bind_test_tables(
          owned.context, owned.program, descriptor,
          std::pmr::get_default_resource(), kOps);
    });
    ::_exit(result == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH ? 0 : 1);
  }
  int child_status{};
  assert(::waitpid(child, &child_status, 0) == child);
  assert(WIFEXITED(child_status));
  assert(WEXITSTATUS(child_status) == 0);
#endif
}

}

int main() {
  success_and_reordering();
  inventory_and_precedence();
  context_failures();
  canonical_input_error_precedence();
  table_and_field_failures();
  repeated_reads_and_empty_relations();
  scalar_cardinality();
  type_authority_precedence();
  canonical_types_beyond_the_retired_table_bind();
  exact_parameter_binding_is_fail_closed();
  geometry_binding();
  wkb_sidecar_binding();
  wkb_forms_binding();
  narrowed_geometry_binding();
  zero_row_geometry_evidence();
  wide_binding();
  child_process_rejected();
  allocation_rollback();
}
