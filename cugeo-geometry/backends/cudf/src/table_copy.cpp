// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "table_records.hpp"

#include "api_boundary.hpp"
#include "process_identity.hpp"

#include <unordered_set>
#include <utility>

cugeo_geometry_cudf_table::cugeo_geometry_cudf_table(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    cugeo::geometry::cudf::detail::TablePreflight const& metadata, void* native_state,
    cugeo_geometry_cudf_table_native_state_destroy_fn native_state_destroy)
    : RefCounted(resource),
      context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      metadata_(metadata, resource),
      owners_(resource),
      native_state_(native_state),
      native_state_destroy_(native_state_destroy) {
  using cugeo::geometry::cudf::detail::StatusError;
  if (resource == nullptr || context_ == nullptr ||
      ((native_state_ == nullptr) != (native_state_destroy_ == nullptr))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "invalid table construction");
  }

  std::pmr::unordered_set<cugeo_geometry_cudf_external_owner*> unique(resource);
  unique.reserve(metadata_.columns.size() + metadata_.geometries.size());
  owners_.reserve(metadata_.columns.size() + metadata_.geometries.size());
  auto append = [&](std::uintptr_t address) {
    if (address == 0) return;
    auto* owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(address);
    if (unique.insert(owner).second) owners_.push_back(owner);
  };
  for (auto const& column : metadata_.columns) {
    append(column.storage_owner_handle);
  }
  for (auto const& geometry : metadata_.geometries) {
    append(geometry.storage_owner_handle);
  }

  context_->retain();
  for (auto* owner : owners_) cugeo::geometry::cudf::detail::retain_external_owner(owner);
}

void cugeo_geometry_cudf_table::destroy() noexcept {
  if (native_state_ != nullptr) {
    native_state_destroy_(native_state_);
    native_state_ = nullptr;
  }
  for (auto* owner : owners_) {
    cugeo::geometry::cudf::detail::release_external_owner(owner);
  }
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_table* copy_table(cugeo_geometry_cudf_context* context, TablePreflight const& preflight,
                        std::pmr::memory_resource* resource, void* native_state,
                        cugeo_geometry_cudf_table_native_state_destroy_fn native_state_destroy) {
  try {
    if (resource == nullptr || context == nullptr ||
        context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "table context process mismatch");
    }
    auto validate_owner = [](std::uintptr_t address) {
      if (address == 0) return;
      auto* owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(address);
      if (!external_owner_usable(owner)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                          "table storage owner process mismatch");
      }
    };
    for (auto const& column : preflight.columns) {
      validate_owner(column.storage_owner_handle);
    }
    for (auto const& geometry : preflight.geometries) {
      validate_owner(geometry.storage_owner_handle);
    }
    return allocate_object<cugeo_geometry_cudf_table>(resource, context, preflight,
                                        native_state, native_state_destroy);
  } catch (...) {
    if (native_state != nullptr && native_state_destroy != nullptr) {
      native_state_destroy(native_state);
    }
    throw;
  }
}

void retain_table(cugeo_geometry_cudf_table* table) noexcept {
  if (table != nullptr && table->creator_pid() == current_process_id()) table->retain();
}

void release_table(cugeo_geometry_cudf_table* table) noexcept {
  if (table != nullptr && table->creator_pid() == current_process_id()) table->release();
}

}
