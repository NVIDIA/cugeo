// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "handles.hpp"
#include "logical_type_contract.hpp"
#include "support/failing_resource.hpp"
#include "table_records.hpp"
#include "table_validation.hpp"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

cugeo_geometry_cudf_bytes bytes(std::string const& value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_identity identity(std::uint64_t value) { return {value, value + 1}; }

cugeo_geometry_cudf_digest256 digest(std::uint8_t value) {
  cugeo_geometry_cudf_digest256 result{};
  result.bytes[0] = value;
  return result;
}

struct OwnerState {
  std::atomic<unsigned> calls{};
};

void release_owner(void* opaque) {
  static_cast<OwnerState*>(opaque)->calls.fetch_add(1, std::memory_order_relaxed);
}

cugeo_geometry_cudf_external_owner* make_owner(OwnerState& state,
                                 std::pmr::memory_resource* resource) {
  cugeo_geometry_cudf_external_owner_desc descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  descriptor.state = &state;
  descriptor.release = release_owner;
  return cugeo::geometry::cudf::detail::create_external_owner(descriptor, resource);
}

struct Fixture {
  std::string input{"roads"};
  std::string domain{"road rows"};
  std::string first_name{"class"};
  std::string second_name{"speed"};
  std::int32_t first_values[2]{1, 2};
  std::int32_t second_values[2]{30, 40};
  cugeo_geometry_cudf_column_desc columns[2]{};
  cugeo_geometry_cudf_table_desc table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);

  explicit Fixture(cugeo_geometry_cudf_external_owner* owner) {
    for (auto& column : columns) {
      column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
      column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      column.type_digest =
          *cugeo::geometry::cudf::detail::canonical_value_type_digest(
              CUGEO_GEOMETRY_CUDF_TYPE_INT32, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
              CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE, 0);
      column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
      column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      column.row_count = 2;
      column.values_bytes = sizeof(first_values);
      column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
      column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
      column.column_version = identity(10);
      column.column_owner = identity(12);
      column.storage_owner = owner;
    }
    columns[0].field_id = 7;
    columns[0].field_name = bytes(first_name);
    columns[0].values = first_values;
    columns[1].field_id = 3;
    columns[1].field_name = bytes(second_name);
    columns[1].values = second_values;
    table.input_id = bytes(input);
    table.row_domain_name = bytes(domain);
    table.row_count = 2;
    table.column_count = 2;
    table.columns = columns;
    table.table_version = identity(20);
    table.table_owner = identity(22);
    table.row_domain_version = identity(24);
    table.row_domain_owner = identity(26);
  }
};

struct NativeState {
  std::atomic<unsigned>* destructions;
};

void destroy_native(void* opaque) noexcept {
  auto* state = static_cast<NativeState*>(opaque);
  state->destructions->fetch_add(1, std::memory_order_relaxed);
  delete state;
}

using cugeo::geometry::cudf::test::FailingResource;

cugeo_geometry_cudf_context* make_context(std::pmr::memory_resource* resource) {
  return cugeo::geometry::cudf::detail::create_test_context(digest(1), resource);
}

void immutable_snapshot_and_lifetime() {
  auto* resource = std::pmr::get_default_resource();
  OwnerState owner_state;
  auto* owner = make_owner(owner_state, resource);
  auto* context = make_context(resource);
  Fixture fixture(owner);
  auto preflight = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, resource);

  fixture.input.assign("xxxxx");
  fixture.first_name.assign("xxxxx");
  fixture.columns[0].values = nullptr;
  fixture.columns[0].storage_owner = nullptr;
  fixture.table.columns = nullptr;

  std::atomic<unsigned> native_destructions{};
  auto* table = cugeo::geometry::cudf::detail::copy_table(
      context, std::move(preflight), resource,
      new NativeState{&native_destructions}, destroy_native);
  auto const& snapshot = table->metadata();
  assert(snapshot.columns.size() == 2);
  assert(snapshot.columns[0].field_id == 7 && snapshot.columns[1].field_id == 3);
  assert(snapshot.columns[0].values_address ==
         reinterpret_cast<std::uintptr_t>(fixture.first_values));
  assert(table->retained_owners().size() == 1);
  assert(snapshot.text[snapshot.input_id.offset] == 'r');
  assert(snapshot.text[snapshot.columns[0].field_name.offset] == 'c');
  assert(context->reference_count_for_test() == 2);
  assert(owner->reference_count_for_test() == 2);

  owner->release();
  context->release();
  assert(owner_state.calls.load(std::memory_order_relaxed) == 0);

  table->retain();
  std::vector<std::thread> workers;
  for (unsigned index = 0; index < 4; ++index) {
    workers.emplace_back([table] {
      for (unsigned iteration = 0; iteration < 2'000; ++iteration) {
        table->retain();
        assert(table->metadata().row_count == 2);
        table->release();
      }
    });
  }
  for (auto& worker : workers) worker.join();
  table->release();
  table->release();
  assert(native_destructions.load(std::memory_order_relaxed) == 1);
  assert(owner_state.calls.load(std::memory_order_relaxed) == 1);
}

void allocation_failures_are_atomic() {
  bool succeeded = false;
  std::size_t refused_runs = 0;
  for (std::size_t fail_at = 0; fail_at < 32 && !succeeded; ++fail_at) {
    OwnerState owner_state;
    auto* owner = make_owner(owner_state, std::pmr::get_default_resource());
    auto* context = make_context(std::pmr::get_default_resource());
    Fixture fixture(owner);
    auto preflight = cugeo::geometry::cudf::detail::validate_table_preflight(
        fixture.table, std::pmr::get_default_resource());
    FailingResource resource(fail_at);
    std::atomic<unsigned> native_destructions{};
    cugeo_geometry_cudf_table* table = nullptr;
    std::unique_ptr<NativeState, decltype(&destroy_native)> state{
        new NativeState{&native_destructions}, destroy_native};
    try {
      table = cugeo::geometry::cudf::detail::copy_table(
          context, std::move(preflight), &resource,
          state.release(), destroy_native);
      succeeded = true;
      assert(resource.refusals() == 0);
    } catch (std::bad_alloc const&) {
      assert(resource.refusals() != 0);
      ++refused_runs;
      assert(context->reference_count_for_test() == 1);
      assert(owner->reference_count_for_test() == 1);
    }
    if (table != nullptr) table->release();
    assert(native_destructions.load(std::memory_order_relaxed) == 1);
    assert(resource.outstanding() == 0);
    owner->release();
    context->release();
    assert(owner_state.calls.load(std::memory_order_relaxed) == 1);
  }
  assert(succeeded && refused_runs != 0);
}

void table_owns_an_allocator_independent_clone() {
  auto* resource = std::pmr::get_default_resource();
  OwnerState owner_state;
  auto* owner = make_owner(owner_state, resource);
  auto* context = make_context(resource);
  Fixture fixture(owner);
  cugeo_geometry_cudf_table* table{};
  {
    FailingResource validation_resource(1024);
    auto preflight = cugeo::geometry::cudf::detail::validate_table_preflight(
        fixture.table, &validation_resource);
    table = cugeo::geometry::cudf::detail::copy_table(context, preflight, resource);
    assert(validation_resource.outstanding() != 0);
  }
  fixture.input.assign("xxxxx");
  assert(table->metadata().text[table->metadata().input_id.offset] == 'r');
  owner->release();
  context->release();
  table->release();
  assert(owner_state.calls.load(std::memory_order_relaxed) == 1);
}

void inherited_handle_is_inert() {
#if defined(__unix__) || defined(__APPLE__)
  auto* resource = std::pmr::get_default_resource();
  OwnerState owner_state;
  auto* owner = make_owner(owner_state, resource);
  auto* context = make_context(resource);
  Fixture fixture(owner);
  auto preflight = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, resource);
  auto* table = cugeo::geometry::cudf::detail::copy_table(
      context, std::move(preflight), resource);
  auto child = fork();
  assert(child >= 0);
  if (child == 0) {
    cugeo::geometry::cudf::detail::retain_table(table);
    cugeo::geometry::cudf::detail::release_table(table);
    cugeo::geometry::cudf::detail::release_table(table);
    std::_Exit(0);
  }
  int status{};
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  assert(owner_state.calls.load(std::memory_order_relaxed) == 0);
  owner->release();
  context->release();
  cugeo::geometry::cudf::detail::release_table(table);
  assert(owner_state.calls.load(std::memory_order_relaxed) == 1);
#endif
}

void inherited_inputs_cannot_build_a_table() {
#if defined(__unix__) || defined(__APPLE__)
  auto* resource = std::pmr::get_default_resource();
  OwnerState owner_state;
  auto* owner = make_owner(owner_state, resource);
  auto* context = make_context(resource);
  Fixture fixture(owner);
  auto preflight = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, resource);
  auto child = fork();
  assert(child >= 0);
  if (child == 0) {
    try {
      (void)cugeo::geometry::cudf::detail::copy_table(context, preflight, resource);
      std::_Exit(71);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      if (error.status() != CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) std::_Exit(72);
    }
    auto* child_context = make_context(resource);
    try {
      (void)cugeo::geometry::cudf::detail::copy_table(child_context, preflight, resource);
      std::_Exit(73);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      child_context->release();
      if (error.status() != CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) std::_Exit(74);
    }
    std::_Exit(0);
  }
  int status{};
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  assert(owner_state.calls.load(std::memory_order_relaxed) == 0);
  owner->release();
  context->release();
  assert(owner_state.calls.load(std::memory_order_relaxed) == 1);
#endif
}

}

int main() {
  immutable_snapshot_and_lifetime();
  allocation_failures_are_atomic();
  table_owns_an_allocator_independent_clone();
  inherited_handle_is_inert();
  inherited_inputs_cannot_build_a_table();
}
