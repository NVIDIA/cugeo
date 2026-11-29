// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "handles.hpp"

#include "api_boundary.hpp"
#include "process_identity.hpp"
#include "table_records.hpp"

void cugeo_geometry_cudf_external_owner::destroy() noexcept {
  void* state = state_;
  auto callback = callback_;
  auto* alias_table = alias_table_;
  auto* owner_resource = resource();
  this->~cugeo_geometry_cudf_external_owner();
  owner_resource->deallocate(this, sizeof(cugeo_geometry_cudf_external_owner),
                             alignof(cugeo_geometry_cudf_external_owner));
  try {
    if (callback != nullptr) callback(state);
  } catch (...) {
    // A foreign callback must not unwind across its declared C boundary.
  }
  if (alias_table != nullptr) alias_table->release();
}

namespace cugeo::geometry::cudf::detail {

bool external_owner_usable(cugeo_geometry_cudf_external_owner const* owner) noexcept {
  return owner != nullptr && owner->creator_pid() == current_process_id();
}

cugeo_geometry_cudf_external_owner* create_external_owner(cugeo_geometry_cudf_external_owner_desc const& descriptor,
                                             std::pmr::memory_resource* resource) {
  require_header(descriptor, "external owner ABI");
  if (!reserved_zero(descriptor.reserved, 4)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "external owner reserved fields");
  }
  if (descriptor.release == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "external owner release callback");
  }
  return allocate_object<cugeo_geometry_cudf_external_owner>(resource, descriptor.state,
                                                descriptor.release,
                                                current_process_id());
}

cugeo_geometry_cudf_external_owner* create_table_alias_owner(
    cugeo_geometry_cudf_table* table, std::pmr::memory_resource* resource) {
  if (resource == nullptr || table == nullptr ||
      table->creator_pid() != current_process_id() ||
      table->native_state() == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table alias owner");
  }
  table->retain();
  try {
    return allocate_object<cugeo_geometry_cudf_external_owner>(
        resource, nullptr, nullptr, current_process_id(), table);
  } catch (...) {
    table->release();
    throw;
  }
}

cugeo_geometry_cudf_table* external_owner_alias_table(cugeo_geometry_cudf_external_owner const* owner) noexcept {
  return external_owner_usable(owner) ? owner->alias_table() : nullptr;
}

void retain_external_owner(cugeo_geometry_cudf_external_owner* owner) noexcept {
  if (external_owner_usable(owner)) owner->retain();
}

void release_external_owner(cugeo_geometry_cudf_external_owner* owner) noexcept {
  if (external_owner_usable(owner)) owner->release();
}

}
