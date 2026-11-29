// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ref_counted.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <memory_resource>
#include <span>
#include <vector>

using cugeo_geometry_cudf_native_state_destroy_fn = void (*)(void*) noexcept;

struct cugeo_geometry_cudf_context final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_context(std::pmr::memory_resource* resource,
                cugeo_geometry_cudf_digest256 backend);
  cugeo_geometry_cudf_context(std::pmr::memory_resource* resource,
                cugeo_geometry_cudf_context_info info,
                void* native_state,
                cugeo_geometry_cudf_native_state_destroy_fn native_state_destroy);

  cugeo_geometry_cudf_digest256 const& backend_digest() const noexcept { return backend_; }
  cugeo_geometry_cudf_context_info const& info() const noexcept { return info_; }
  std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  void* native_state() const noexcept { return native_state_; }
  std::pmr::memory_resource* memory_resource() const noexcept { return resource(); }
  std::pmr::memory_resource* resource_for_destroy() const noexcept { return resource(); }

 private:
  void destroy() noexcept override;
  cugeo_geometry_cudf_digest256 backend_{};
  cugeo_geometry_cudf_context_info info_{};
  std::uint64_t creator_pid_{};
  void* native_state_{};
  cugeo_geometry_cudf_native_state_destroy_fn native_state_destroy_{};
};

namespace cugeo::geometry::cudf::detail {

bool digest_equal(cugeo_geometry_cudf_digest256 const& left, cugeo_geometry_cudf_digest256 const& right) noexcept;
cugeo_geometry_cudf_context* create_test_context(cugeo_geometry_cudf_digest256 backend,
                                   std::pmr::memory_resource* resource);

}
