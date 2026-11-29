// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "handles.hpp"
#include "ref_counted.hpp"
#include "table_validation.hpp"

#include <cstdint>
#include <memory_resource>
#include <span>
#include <vector>

using cugeo_geometry_cudf_table_native_state_destroy_fn = void (*)(void*) noexcept;

struct cugeo_geometry_cudf_table final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_table(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
              cugeo::geometry::cudf::detail::TablePreflight const& metadata,
              void* native_state,
              cugeo_geometry_cudf_table_native_state_destroy_fn native_state_destroy);

  cugeo::geometry::cudf::detail::TablePreflight const& metadata() const noexcept {
    return metadata_;
  }
  cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  void* native_state() const noexcept { return native_state_; }
  std::span<cugeo_geometry_cudf_external_owner* const> retained_owners() const noexcept {
    return owners_;
  }
  std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }

 private:
  void destroy() noexcept override;

  cugeo_geometry_cudf_context* context_{};
  std::uint64_t creator_pid_{};
  cugeo::geometry::cudf::detail::TablePreflight metadata_;
  std::pmr::vector<cugeo_geometry_cudf_external_owner*> owners_;
  void* native_state_{};
  cugeo_geometry_cudf_table_native_state_destroy_fn native_state_destroy_{};
};

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_table* copy_table(cugeo_geometry_cudf_context* context, TablePreflight const& preflight,
                        std::pmr::memory_resource* resource,
                        void* native_state = nullptr,
                        cugeo_geometry_cudf_table_native_state_destroy_fn native_state_destroy = nullptr);
void retain_table(cugeo_geometry_cudf_table* table) noexcept;
void release_table(cugeo_geometry_cudf_table* table) noexcept;

}
