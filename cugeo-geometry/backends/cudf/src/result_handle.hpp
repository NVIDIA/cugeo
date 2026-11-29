// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "native_result_state.hpp"
#include "ref_counted.hpp"

#include <cstdint>
#include <memory>
#include <memory_resource>

struct cugeo_geometry_cudf_result final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_result(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
               std::unique_ptr<cugeo::geometry::cudf::detail::NativeResultState> state);

  [[nodiscard]] cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  [[nodiscard]] std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  [[nodiscard]] cugeo::geometry::cudf::detail::NativeResultState const& state() const noexcept {
    return *state_;
  }
  [[nodiscard]] cugeo::geometry::cudf::detail::NativeResultState& state() noexcept { return *state_; }
  [[nodiscard]] std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }

 private:
  void destroy() noexcept override;

  cugeo_geometry_cudf_context* context_{};
  std::uint64_t creator_pid_{};
  std::unique_ptr<cugeo::geometry::cudf::detail::NativeResultState> state_;
};

namespace cugeo::geometry::cudf::detail {

[[nodiscard]] cugeo_geometry_cudf_result* create_result_handle(
    cugeo_geometry_cudf_context* context, std::unique_ptr<NativeResultState> state,
    std::pmr::memory_resource* resource);
void retain_result(cugeo_geometry_cudf_result* result) noexcept;
void release_result(cugeo_geometry_cudf_result* result) noexcept;

}
