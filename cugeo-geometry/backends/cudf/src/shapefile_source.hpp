// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "ref_counted.hpp"

#include <cstdint>
#include <memory>
#include <memory_resource>

namespace cugeo::geometry::cudf::detail {
// State fixed at open: the held .shp and .dbf (datasources and stamps), the
// .shx bytes, the .dbf header and codepage and the published column
// metadata. Defined in shapefile_source.cpp.
struct ShapefileOpened;
}

struct cugeo_geometry_cudf_shapefile_source final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_shapefile_source(std::pmr::memory_resource*, cugeo_geometry_cudf_context*,
                         std::shared_ptr<cugeo::geometry::cudf::detail::ShapefileOpened>);

  cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }
  cugeo::geometry::cudf::detail::ShapefileOpened const& opened() const noexcept {
    return *opened_;
  }

 private:
  void destroy() noexcept override;
  cugeo_geometry_cudf_context* context_{};
  std::uint64_t creator_pid_{};
  std::shared_ptr<cugeo::geometry::cudf::detail::ShapefileOpened> opened_;
};
