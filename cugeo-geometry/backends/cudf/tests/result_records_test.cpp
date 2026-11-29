// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "result_dispatch_fixture.hpp"
#include "result_plan.hpp"
#include "result_records.hpp"
#include "support/failing_resource.hpp"

#include <array>
#include <cassert>
#include <memory_resource>
#include <limits>
#include <string_view>

namespace {

using cugeo::geometry::cudf::detail::ProgramExecutionOperation;
using cugeo::geometry::cudf::detail::ResultPlan;
using cugeo::geometry::cudf::detail::ResultColumnPublication;
using cugeo::geometry::cudf::detail::ResultIdentityOps;
using cugeo::geometry::cudf::detail::ResultPublication;
using cugeo::geometry::cudf::detail::ResultStorageKind;
using cugeo::geometry::cudf::detail::StatusError;

struct IdentityState final {
  std::uint64_t next{1000};
  bool collide{};
};

cugeo_geometry_cudf_identity identity(void* opaque) noexcept {
  auto& state = *static_cast<IdentityState*>(opaque);
  if (state.collide) return {41, 42};
  return {90, state.next++};
}

cugeo_geometry_cudf_status status(auto&& call) {
  try {
    call();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

using cugeo::geometry::cudf::test::FailingResource;

struct Harness final {
  cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
  std::unique_ptr<cugeo::geometry::cudf::detail::ProgramTableBinding> binding;
  std::unique_ptr<ResultPlan> plan;
  std::array<ResultColumnPublication, 3> columns{};
  ResultPublication publication{};
  IdentityState identities{};

  Harness() : binding(fixture.bind()) {
    plan = cugeo::geometry::cudf::detail::build_transformed_result_plan(
      *fixture.program->execution_schema(), 7,
      fixture.execute.result_row_domain_version,
      fixture.execute.result_row_domain_owner, std::pmr::get_default_resource());
    for (std::size_t ordinal = 0; ordinal < columns.size(); ++ordinal) {
      auto& column = columns[ordinal];
      auto const& mapping = plan->outputs()[ordinal];
      column.read_index = mapping.read_index;
      column.input_index = mapping.input_index;
      column.source_field_offset = mapping.source_field_offset;
      column.table_field_ordinal = mapping.table_field_ordinal;
      column.source_field_id = mapping.source_field_id;
      column.field_id = 200 + ordinal;
      column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      column.nullable = 1;
      column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      column.field_name = cugeo::geometry::cudf::test::bytes(
        fixture.fixture.same_name.data(), fixture.fixture.same_name.size());
      column.row_count = 7;
      bool const source_b = ordinal != 1;
      column.values = source_b ? 0x2000 : 0x1000;
      column.values_bytes = 28;
      column.values_allocation = {
        CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, source_b ? 0x2000u : 0x1000u, 64,
        source_b ? 0xb002u : 0xa001u};
      column.validity_encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
      column.validity = 0x3000;
      column.validity_bytes = 1;
      column.validity_allocation = {CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, 0x3000, 16, 0xc003};
    }
    publication.storage = ResultStorageKind::owned_columns;
    publication.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    publication.row_count = 7;
    publication.contract = fixture.execute.result_contract;
    publication.result_version = fixture.execute.result_version;
    publication.result_owner = fixture.execute.result_owner;
    publication.row_domain_version = fixture.execute.result_row_domain_version;
    publication.row_domain_owner = fixture.execute.result_row_domain_owner;
    publication.columns = columns;
  }

  [[nodiscard]] auto build(
    std::pmr::memory_resource* resource = std::pmr::get_default_resource()) {
    return cugeo::geometry::cudf::detail::build_result_records(
      *fixture.program->execution_schema(), *plan, publication, resource,
      ResultIdentityOps{identity, &identities});
  }
};

void exact_info_alias_ledger_and_fresh_identities() {
  Harness harness;
  auto records = harness.build();
  auto const& info = records->info();
  assert(info.struct_size == sizeof(cugeo_geometry_cudf_result_info));

  assert(info.shape == CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
  assert(info.residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA);
  assert(info.row_count == 7 && info.column_count == 3);
  assert(info.retained_device_bytes == 144 && info.retained_host_bytes == 0);
  assert(records->storage() == ResultStorageKind::owned_columns);
  assert(records->columns().size() == 3);
  assert(records->allocations().size() == 3);
  assert(records->columns()[0].values == records->columns()[2].values);
  assert(records->columns()[0].table_field_ordinal == 0);
  assert(records->columns()[1].table_field_ordinal == 1);
  assert(records->columns()[2].table_field_ordinal == 2);
  assert(records->columns()[0].values_allocation ==
         records->columns()[2].values_allocation);
  assert(records->columns()[0].column_version.lo == 1000);
  assert(records->columns()[0].column_owner.lo == 1001);
  assert(records->columns()[2].column_version.lo == 1004);
  assert(records->columns()[0].column_version.lo !=
         records->columns()[2].column_version.lo);
  auto copied_name = records->text(records->columns()[1].name);
  harness.fixture.fixture.same_name.fill('x');
  assert(std::string_view(reinterpret_cast<char const*>(copied_name.data()),
                          copied_name.size()) == "same");

  Harness owned;
  owned.publication.storage = ResultStorageKind::owned_columns;
  auto owning_records = owned.build();
  assert(owning_records->storage() == ResultStorageKind::owned_columns);
}

void publication_fails_closed_on_every_sealed_dimension() {
  auto expect_internal = [](auto mutate) {
    Harness harness;
    mutate(harness);
    assert(status([&] { (void)harness.build(); }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  };
  expect_internal([](Harness& h) { h.publication.row_count = 8; });
  expect_internal([](Harness& h) { h.publication.shape = CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR; });
  expect_internal([](Harness& h) {
    h.publication.contract.result_contract.bytes[0] ^= 1;
  });
  expect_internal([](Harness& h) {
    h.publication.contract.physical_program_seal.bytes[0] ^= 1;
  });
  expect_internal([](Harness& h) { h.publication.row_domain_owner.lo ^= 1; });
  expect_internal([](Harness& h) { h.columns[0].field_id = 201; });
  expect_internal([](Harness& h) { h.columns[0].table_field_ordinal = 2; });
  expect_internal([](Harness& h) { h.columns[0].source_field_id = 100; });
  expect_internal([](Harness& h) {
    // Hostile A,A,A publication: physical A evidence cannot claim B lineage.
    h.columns[0].source_field_offset = h.columns[1].source_field_offset;
    h.columns[0].table_field_ordinal = h.columns[1].table_field_ordinal;
    h.columns[0].source_field_id = h.columns[1].source_field_id;
    h.columns[2].source_field_offset = h.columns[1].source_field_offset;
    h.columns[2].table_field_ordinal = h.columns[1].table_field_ordinal;
    h.columns[2].source_field_id = h.columns[1].source_field_id;
  });
  expect_internal([](Harness& h) { h.columns[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64; });
  expect_internal([](Harness& h) { h.columns[0].nullable = 0; });
  expect_internal([](Harness& h) { h.columns[0].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL; });
  expect_internal([](Harness& h) { h.columns[0].element_offset = 1; });
  expect_internal([](Harness& h) { h.columns[0].values_bytes = 27; });
  expect_internal([](Harness& h) { h.columns[0].values = 0x2040; });
  expect_internal([](Harness& h) {
    h.columns[0].values_allocation.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
  });
  expect_internal([](Harness& h) {
    auto const maximum = std::numeric_limits<std::uintptr_t>::max();
    h.columns[0].values = maximum - 8;
    h.columns[0].values_allocation = {CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, maximum - 8, 64, 9};
  });
  expect_internal([](Harness& h) { h.columns[0].validity_bit_offset = 1; });
  expect_internal([](Harness& h) {
    h.columns[2].values_allocation.allocation_bytes = 63;
  });
  expect_internal([](Harness& h) {
    h.columns[1].values = 0x2010;
    h.columns[1].values_allocation = {CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, 0x2010, 64, 0xd004};
  });
  expect_internal([](Harness& h) { h.identities.collide = true; });
}

void zero_column_relation_keeps_its_row_count() {
  using namespace cugeo::geometry::cudf::detail;
  cugeo::geometry::cudf::test::ZeroColumnRuntimeFixture fixture;
  auto binding = fixture.bind();
  auto plan = build_transformed_result_plan(
    *fixture.program->execution_schema(), 19,
    fixture.execute.result_row_domain_version,
    fixture.execute.result_row_domain_owner, std::pmr::get_default_resource());
  assert(plan->outputs().empty() && plan->row_count() == 19);
  ResultPublication publication{};
  publication.storage = ResultStorageKind::owned_columns;
  publication.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  publication.row_count = 19;
  publication.contract = fixture.execute.result_contract;
  publication.result_version = fixture.execute.result_version;
  publication.result_owner = fixture.execute.result_owner;
  publication.row_domain_version = fixture.execute.result_row_domain_version;
  publication.row_domain_owner = fixture.execute.result_row_domain_owner;
  IdentityState identities{};
  auto records = build_result_records(
    *fixture.program->execution_schema(), *plan, publication,
    std::pmr::get_default_resource(), ResultIdentityOps{identity, &identities});
  assert(records->info().row_count == 19);
  assert(records->info().column_count == 0);
  assert(records->allocations().empty());
}

void publication_allocation_failures_roll_back() {
  Harness baseline_harness;
  FailingResource baseline(static_cast<std::size_t>(-1));
  {
    auto records = baseline_harness.build(&baseline);
    assert(records->columns().size() == 3);
  }
  auto const requests = baseline.requests();
  assert(requests != 0 && baseline.outstanding() == 0);
  for (std::size_t failure = 0; failure < requests; ++failure) {
    Harness harness;
    FailingResource resource(failure);
    bool failed{};
    try {
      (void)harness.build(&resource);
    } catch (std::bad_alloc const&) {
      failed = true;
    }
    assert(failed);
    assert(resource.outstanding() == 0);
  }
}

}

int main() {
  exact_info_alias_ledger_and_fresh_identities();
  publication_fails_closed_on_every_sealed_dimension();
  zero_column_relation_keeps_its_row_count();
  publication_allocation_failures_roll_back();
}
