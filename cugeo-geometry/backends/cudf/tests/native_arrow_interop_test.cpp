// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_arrow_interop.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>

#include <array>
#include <cassert>
#include <stdexcept>
#include <string_view>
#include <vector>

using cugeo::geometry::cudf::detail::NativeArrowDeviceRoot;
using cugeo::geometry::cudf::detail::NativeArrowSchemaRoot;

namespace {

void throwing_release(ArrowSchema*) { throw std::runtime_error("release"); }
void uncleared_release(ArrowSchema*) {}

struct DeviceReleaseState final {
  std::size_t calls{};
  bool throws{};
  bool clears{};
};

void controlled_device_release(ArrowArray* array)
{
  auto* state = static_cast<DeviceReleaseState*>(array->private_data);
  assert(state != nullptr);
  ++state->calls;
  if (state->throws) throw std::runtime_error("device release");
  if (state->clears) array->release = nullptr;
}

NativeArrowDeviceRoot device_root(DeviceReleaseState& state)
{
  auto* value = new ArrowDeviceArray{};
  value->array.release = controlled_device_release;
  value->array.private_data = &state;
  return {value};
}

}

int main()
{
  auto const& ops = cugeo::geometry::cudf::detail::real_native_arrow_interop_ops();
  assert(ops.to_schema != nullptr && ops.to_device != nullptr &&
         ops.release_schema != nullptr && ops.release_device != nullptr);
  std::vector<::cudf::column_view> no_columns;
  ::cudf::table_view zero_columns(no_columns, 7);
  NativeArrowSchemaRoot root{};
  using cugeo::geometry::cudf::detail::NativeArrowColumnSchema;
  std::span<NativeArrowColumnSchema const> no_names;
  assert(ops.to_schema(zero_columns, no_names, &root) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(root.value != nullptr && root.value->release != nullptr);
  assert(root.value->n_children == 0 && root.value->children == nullptr);
  assert(ops.release_schema(&root) == CUGEO_GEOMETRY_CUDF_SUCCESS && root.value == nullptr);

  std::array<NativeArrowColumnSchema, 1> extra{{{"extra"}}};
  assert(ops.to_schema(zero_columns, extra, &root) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  assert(root.value == nullptr);
  assert(ops.to_schema(zero_columns, no_names, nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  ::cudf::column_view int32(::cudf::data_type{::cudf::type_id::INT32}, 0,
                          nullptr, nullptr, 0);
  ::cudf::column_view boolean(::cudf::data_type{::cudf::type_id::BOOL8}, 0,
                            nullptr, nullptr, 0);
  std::vector<::cudf::column_view> columns{int32, boolean};
  ::cudf::table_view table(columns, 0);
  std::array<NativeArrowColumnSchema, 2> names{{{"duplicate"}, {"duplicate"}}};
  assert(ops.to_schema(table, names, &root) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(root.value->n_children == 2);
  assert(std::string_view(root.value->children[0]->format) == "i");
  assert(std::string_view(root.value->children[1]->format) == "b");
  assert(std::string_view(root.value->children[0]->name) == "duplicate");
  assert(std::string_view(root.value->children[1]->name) == "duplicate");
  assert(ops.release_schema(&root) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  root.value = new ArrowSchema{};
  root.value->release = throwing_release;
  assert(ops.release_schema(&root) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(root.value != nullptr);
  root.value->release = nullptr;
  assert(ops.release_schema(&root) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  root.value = new ArrowSchema{};
  root.value->release = uncleared_release;
  assert(ops.release_schema(&root) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(root.value != nullptr);
  root.value->release = nullptr;
  assert(ops.release_schema(&root) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  NativeArrowDeviceRoot device{};
  assert(ops.release_device(nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  {
    DeviceReleaseState state{0, false, true};
    device = device_root(state);
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(device.value == nullptr && state.calls == 1);
    // A consumed outer root cannot invoke the original callback twice.
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(state.calls == 1);
  }
  {
    DeviceReleaseState state{0, true, false};
    device = device_root(state);
    auto* const retained = device.value;
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(device.value == retained && state.calls == 1);
    state.throws = false;
    state.clears = true;
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(device.value == nullptr && state.calls == 2);
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(state.calls == 2);
  }
  {
    DeviceReleaseState state{0, false, false};
    device = device_root(state);
    auto* const retained = device.value;
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(device.value == retained && state.calls == 1);
    state.clears = true;
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(device.value == nullptr && state.calls == 2);
    assert(ops.release_device(&device) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(state.calls == 2);
  }
}
