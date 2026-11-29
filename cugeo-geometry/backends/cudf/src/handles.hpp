// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ref_counted.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <memory_resource>

struct cugeo_geometry_cudf_external_owner final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_external_owner(std::pmr::memory_resource* resource, void* state,
                       cugeo_geometry_cudf_external_release_fn callback,
                       std::uint64_t creator_pid,
                       cugeo_geometry_cudf_table* alias_table = nullptr) noexcept
      : RefCounted(resource), state_(state), callback_(callback),
        creator_pid_(creator_pid), alias_table_(alias_table) {}

  std::pmr::memory_resource* resource_for_destroy() const noexcept { return resource(); }
  std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  cugeo_geometry_cudf_table* alias_table() const noexcept { return alias_table_; }

 private:
  void destroy() noexcept override;

  void* state_;
  cugeo_geometry_cudf_external_release_fn callback_;
  std::uint64_t creator_pid_;
  cugeo_geometry_cudf_table* alias_table_;
};

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_external_owner* create_external_owner(cugeo_geometry_cudf_external_owner_desc const& descriptor,
                                             std::pmr::memory_resource* resource);
cugeo_geometry_cudf_external_owner* create_table_alias_owner(
    cugeo_geometry_cudf_table* table, std::pmr::memory_resource* resource);
cugeo_geometry_cudf_table* external_owner_alias_table(cugeo_geometry_cudf_external_owner const* owner) noexcept;
void retain_external_owner(cugeo_geometry_cudf_external_owner* owner) noexcept;
void release_external_owner(cugeo_geometry_cudf_external_owner* owner) noexcept;
bool external_owner_usable(cugeo_geometry_cudf_external_owner const* owner) noexcept;

}
